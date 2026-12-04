"""Windows handle-relative file operations for the non-authoritative audit store."""

from __future__ import annotations

import ctypes
import msvcrt
import os
from ctypes import wintypes
from pathlib import Path


_KERNEL = ctypes.WinDLL("kernel32", use_last_error=True)
_NTDLL = ctypes.WinDLL("ntdll", use_last_error=True)
_REPARSE = 0x400
_DIRECTORY = 0x10
_READ_ATTRIBUTES = 0x80
_LIST_DIRECTORY = 0x1
_ADD_FILE = 0x2
_SYNCHRONIZE = 0x100000
_GENERIC_READ = 0x80000000
_GENERIC_WRITE = 0x40000000
_DELETE = 0x10000
_SHARE_ALL = 0x7
_OPEN = 1
_CREATE = 2
_OPEN_IF = 3
_DIRECTORY_FILE = 0x1
_NON_DIRECTORY_FILE = 0x40
_SYNCHRONOUS = 0x20
_OPEN_REPARSE_POINT = 0x200000
_BACKUP_SEMANTICS = 0x02000000


class _UnicodeString(ctypes.Structure):
    _fields_ = (("Length", wintypes.USHORT), ("MaximumLength", wintypes.USHORT),
                ("Buffer", wintypes.LPWSTR))


class _ObjectAttributes(ctypes.Structure):
    _fields_ = (("Length", wintypes.ULONG), ("RootDirectory", wintypes.HANDLE),
                ("ObjectName", ctypes.POINTER(_UnicodeString)), ("Attributes", wintypes.ULONG),
                ("SecurityDescriptor", wintypes.LPVOID), ("SecurityQualityOfService", wintypes.LPVOID))


class _IoStatusBlock(ctypes.Structure):
    _fields_ = (("Status", wintypes.HANDLE), ("Information", ctypes.c_size_t))


class _ByHandleInfo(ctypes.Structure):
    _fields_ = (("FileAttributes", wintypes.DWORD), ("CreationTime", wintypes.FILETIME),
                ("LastAccessTime", wintypes.FILETIME), ("LastWriteTime", wintypes.FILETIME),
                ("VolumeSerialNumber", wintypes.DWORD), ("FileSizeHigh", wintypes.DWORD),
                ("FileSizeLow", wintypes.DWORD), ("NumberOfLinks", wintypes.DWORD),
                ("FileIndexHigh", wintypes.DWORD), ("FileIndexLow", wintypes.DWORD))


_KERNEL.CreateFileW.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                                wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
_KERNEL.CreateFileW.restype = wintypes.HANDLE
_KERNEL.GetFileInformationByHandle.argtypes = (wintypes.HANDLE, ctypes.POINTER(_ByHandleInfo))
_KERNEL.GetFileInformationByHandle.restype = wintypes.BOOL
_KERNEL.CloseHandle.argtypes = (wintypes.HANDLE,)
_KERNEL.CloseHandle.restype = wintypes.BOOL
_KERNEL.SetFileInformationByHandle.argtypes = (wintypes.HANDLE, ctypes.c_int,
                                               wintypes.LPVOID, wintypes.DWORD)
_KERNEL.SetFileInformationByHandle.restype = wintypes.BOOL
_NTDLL.NtCreateFile.argtypes = (ctypes.POINTER(wintypes.HANDLE), wintypes.DWORD,
                               ctypes.POINTER(_ObjectAttributes), ctypes.POINTER(_IoStatusBlock),
                               wintypes.LPVOID, wintypes.ULONG, wintypes.ULONG, wintypes.ULONG,
                               wintypes.ULONG, wintypes.LPVOID, wintypes.ULONG)
_NTDLL.NtCreateFile.restype = ctypes.c_long
_NTDLL.NtSetInformationFile.argtypes = (wintypes.HANDLE, ctypes.POINTER(_IoStatusBlock),
                                        wintypes.LPVOID, wintypes.ULONG, ctypes.c_int)
_NTDLL.NtSetInformationFile.restype = ctypes.c_long
_NTDLL.RtlNtStatusToDosError.argtypes = (ctypes.c_long,)
_NTDLL.RtlNtStatusToDosError.restype = wintypes.ULONG


def _error(code: int, name: str) -> OSError:
    if code in (2, 3):
        return FileNotFoundError(code, "audit path does not exist", name)
    if code in (80, 183):
        return FileExistsError(code, "audit path already exists", name)
    return OSError(code, "Windows audit file operation failed", name)


def _attributes(handle: int) -> int:
    info = _ByHandleInfo()
    if not _KERNEL.GetFileInformationByHandle(handle, ctypes.byref(info)):
        raise _error(ctypes.get_last_error(), "audit handle")
    return info.FileAttributes


def _open_relative(parent: int, name: str, access: int, disposition: int, options: int) -> int:
    if not name or name in (".", "..") or "\\" in name or "/" in name:
        raise ValueError("unsafe audit path component")
    buffer = ctypes.create_unicode_buffer(name)
    length = len(name.encode("utf-16-le"))
    object_name = _UnicodeString(length, length + 2, ctypes.cast(buffer, wintypes.LPWSTR))
    attributes = _ObjectAttributes(ctypes.sizeof(_ObjectAttributes), parent,
                                    ctypes.pointer(object_name), 0x40, None, None)
    io_status = _IoStatusBlock()
    handle = wintypes.HANDLE()
    status = _NTDLL.NtCreateFile(ctypes.byref(handle), access, ctypes.byref(attributes),
                                 ctypes.byref(io_status), None, 0, _SHARE_ALL, disposition,
                                 options | _SYNCHRONOUS | _OPEN_REPARSE_POINT, None, 0)
    if status < 0:
        raise _error(_NTDLL.RtlNtStatusToDosError(status), name)
    return handle.value


class WindowsAuditDirectory:
    """Use a pinned directory handle for every record operation."""

    def __init__(self, path: Path, *, create: bool) -> None:
        absolute = path.absolute()
        if ".." in absolute.parts:
            raise ValueError("audit path contains a parent traversal")
        self._handles: list[int] = []
        try:
            root = _KERNEL.CreateFileW(str(Path(absolute.anchor)),
                                       _LIST_DIRECTORY | _READ_ATTRIBUTES | _SYNCHRONIZE,
                                       _SHARE_ALL, None, 3, _BACKUP_SEMANTICS | _OPEN_REPARSE_POINT, None)
            if root == wintypes.HANDLE(-1).value:
                raise _error(ctypes.get_last_error(), absolute.anchor)
            self._handles.append(root)
            self._check_directory(root)
            parts = (*absolute.parts[1:], "records")
            for index, part in enumerate(parts):
                access = _LIST_DIRECTORY | _READ_ATTRIBUTES | _SYNCHRONIZE
                if create and index == len(parts) - 1:
                    access |= _ADD_FILE
                current = _open_relative(self._handles[-1], part,
                                         access, _OPEN_IF if create else _OPEN, _DIRECTORY_FILE)
                self._handles.append(current)
                self._check_directory(current)
        except Exception:
            self.close()
            raise

    @staticmethod
    def _check_directory(handle: int) -> None:
        attributes = _attributes(handle)
        if not attributes & _DIRECTORY or attributes & _REPARSE:
            raise ValueError("audit directory is a link or non-directory")

    @property
    def handle(self) -> int:
        return self._handles[-1]

    def create_temp(self, name: str) -> int:
        handle = _open_relative(self.handle, name, _GENERIC_WRITE | _DELETE | _READ_ATTRIBUTES | _SYNCHRONIZE,
                                _CREATE, _NON_DIRECTORY_FILE)
        try:
            if _attributes(handle) & _REPARSE:
                raise ValueError("temporary audit file is a link")
            return msvcrt.open_osfhandle(handle, os.O_WRONLY | os.O_BINARY)
        except Exception:
            _KERNEL.CloseHandle(handle)
            raise

    def open_record(self, name: str) -> int:
        handle = _open_relative(self.handle, name, _GENERIC_READ | _READ_ATTRIBUTES | _SYNCHRONIZE,
                                _OPEN, _NON_DIRECTORY_FILE)
        try:
            if _attributes(handle) & _REPARSE:
                raise ValueError("audit record is a link")
            return msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
        except Exception:
            _KERNEL.CloseHandle(handle)
            raise

    def publish(self, descriptor: int, final_name: str) -> None:
        class LinkInfo(ctypes.Structure):
            _fields_ = (("ReplaceIfExists", wintypes.BOOLEAN), ("RootDirectory", wintypes.HANDLE),
                        ("FileNameLength", wintypes.DWORD), ("FileName", wintypes.WCHAR * len(final_name)))

        info = LinkInfo(False, self.handle, len(final_name.encode("utf-16-le")), final_name)
        io_status = _IoStatusBlock()
        status = _NTDLL.NtSetInformationFile(msvcrt.get_osfhandle(descriptor), ctypes.byref(io_status),
                                             ctypes.byref(info), ctypes.sizeof(info), 11)
        if status < 0:
            raise _error(_NTDLL.RtlNtStatusToDosError(status), final_name)

    @staticmethod
    def discard_temp(descriptor: int) -> None:
        class DispositionInfo(ctypes.Structure):
            _fields_ = (("DeleteFile", wintypes.BOOLEAN),)

        info = DispositionInfo(True)
        if not _KERNEL.SetFileInformationByHandle(msvcrt.get_osfhandle(descriptor), 4,
                                                  ctypes.byref(info), ctypes.sizeof(info)):
            raise _error(ctypes.get_last_error(), "temporary audit file")

    def close(self) -> None:
        while self._handles:
            _KERNEL.CloseHandle(self._handles.pop())
