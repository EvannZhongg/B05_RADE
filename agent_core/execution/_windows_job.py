"""Windows command-tree ownership; also the stdlib-only command bootstrap."""

import ctypes
from ctypes import wintypes as w
from pathlib import Path
import subprocess
import sys
import time
from uuid import uuid4


class _BasicLimits(ctypes.Structure):
    _fields_ = [
        ("process_time", ctypes.c_int64), ("job_time", ctypes.c_int64),
        ("flags", w.DWORD), ("minimum_working_set", ctypes.c_size_t),
        ("maximum_working_set", ctypes.c_size_t), ("active_process_limit", w.DWORD),
        ("affinity", ctypes.c_size_t), ("priority", w.DWORD), ("scheduling", w.DWORD),
    ]


class _ExtendedLimits(ctypes.Structure):
    _fields_ = [
        ("basic", _BasicLimits), ("io", ctypes.c_uint64 * 6),
        ("process_memory", ctypes.c_size_t), ("job_memory", ctypes.c_size_t),
        ("peak_process_memory", ctypes.c_size_t), ("peak_job_memory", ctypes.c_size_t),
    ]


class _Accounting(ctypes.Structure):
    _fields_ = [
        ("user_time", ctypes.c_int64), ("kernel_time", ctypes.c_int64),
        ("period_user_time", ctypes.c_int64), ("period_kernel_time", ctypes.c_int64),
        ("page_faults", w.DWORD), ("total_processes", w.DWORD),
        ("active_processes", w.DWORD), ("terminated_processes", w.DWORD),
    ]


def _windows_api():
    api = ctypes.WinDLL("kernel32", use_last_error=True)
    signatures = {
        "CreateJobObjectW": ([ctypes.c_void_p, w.LPCWSTR], w.HANDLE),
        "OpenJobObjectW": ([w.DWORD, w.BOOL, w.LPCWSTR], w.HANDLE),
        "SetInformationJobObject": ([w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD], w.BOOL),
        "QueryInformationJobObject": (
            [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD, ctypes.c_void_p], w.BOOL,
        ),
        "AssignProcessToJobObject": ([w.HANDLE, w.HANDLE], w.BOOL),
        "TerminateJobObject": ([w.HANDLE, w.UINT], w.BOOL),
        "GetCurrentProcess": ([], w.HANDLE),
        "CloseHandle": ([w.HANDLE], w.BOOL),
    }
    for name, (arguments, result) in signatures.items():
        function = getattr(api, name)
        function.argtypes, function.restype = arguments, result
    return api


def _check(success):
    if not success:
        raise ctypes.WinError(ctypes.get_last_error())
    return success


class WindowsCommandJob:
    def __init__(self) -> None:
        self._api = _windows_api()
        self._name = f"RADE-command-{uuid4().hex}"
        self._handle = _check(self._api.CreateJobObjectW(None, self._name))
        try:
            information = _ExtendedLimits()
            # Descendants cannot break away; the host is the only handle owner.
            information.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            _check(self._api.SetInformationJobObject(
                self._handle, 9, ctypes.byref(information), ctypes.sizeof(information),
            ))
        except BaseException:
            self.close()
            raise

    def argv(self, command: list[str]) -> list[str]:
        return [sys.executable, str(Path(__file__).resolve()), self._name, *command]

    def terminate(self) -> None:
        _check(self._api.TerminateJobObject(self._handle, 1))
        information = _Accounting()
        while True:
            _check(self._api.QueryInformationJobObject(
                self._handle, 1, ctypes.byref(information), ctypes.sizeof(information), None,
            ))
            if information.active_processes == 0:
                return
            # Process termination is asynchronous; cwd and spool handles must be released.
            time.sleep(.01)

    def close(self) -> None:
        if self._handle is not None:
            handle, self._handle = self._handle, None
            _check(self._api.CloseHandle(handle))


if __name__ == "__main__":
    api = _windows_api()
    handle = _check(api.OpenJobObjectW(0x1, False, sys.argv[1]))  # JOB_OBJECT_ASSIGN_PROCESS
    try:
        _check(api.AssignProcessToJobObject(handle, api.GetCurrentProcess()))
    finally:
        _check(api.CloseHandle(handle))
    # Join before starting user code so fast-exiting commands cannot leave untracked children.
    sys.exit(subprocess.call(sys.argv[2:]))
