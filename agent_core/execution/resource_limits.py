"""Kernel-enforced limits for an entire command process tree."""

import ctypes
from dataclasses import asdict, dataclass
import os
from pathlib import Path
import sys
import time
from uuid import uuid4


@dataclass(frozen=True)
class ProcessLimits:
    cpu_cores: int = 1
    memory_bytes: int = 512 * 1024 * 1024
    max_processes: int = 16

    def to_dict(self) -> dict:
        return {**asdict(self), "backend": "windows_job" if os.name == "nt" else "cgroup_v2"}


def _windows_api():
    from ctypes import wintypes as w

    api = ctypes.WinDLL("kernel32", use_last_error=True)
    signatures = {
        "CreateJobObjectW": ([ctypes.c_void_p, w.LPCWSTR], w.HANDLE),
        "OpenJobObjectW": ([w.DWORD, w.BOOL, w.LPCWSTR], w.HANDLE),
        "SetInformationJobObject": ([w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD], w.BOOL),
        "AssignProcessToJobObject": ([w.HANDLE, w.HANDLE], w.BOOL),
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


def _create_windows_job(name: str, limits: ProcessLimits):
    from ctypes import wintypes as w

    size = ctypes.c_size_t

    class Basic(ctypes.Structure):
        _fields_ = [("process_time", ctypes.c_int64), ("job_time", ctypes.c_int64),
                    ("flags", w.DWORD), ("minimum_working_set", size), ("maximum_working_set", size),
                    ("active_process_limit", w.DWORD), ("affinity", size),
                    ("priority", w.DWORD), ("scheduling", w.DWORD)]

    class Extended(ctypes.Structure):
        _fields_ = [("basic", Basic), ("io", ctypes.c_uint64 * 6),
                    ("process_memory", size), ("job_memory", size),
                    ("peak_process_memory", size), ("peak_job_memory", size)]

    class CpuRate(ctypes.Structure):
        _fields_ = [("flags", w.DWORD), ("rate", w.DWORD)]

    api = _windows_api()
    handle = _check(api.CreateJobObjectW(None, name))
    try:
        information = Extended()
        # No breakaway: descendants inherit this Job. Closing our handle kills the tree.
        information.basic.flags = 0x8 | 0x200 | 0x2000
        information.basic.active_process_limit = limits.max_processes
        information.job_memory = limits.memory_bytes
        _check(api.SetInformationJobObject(handle, 9, ctypes.byref(information), ctypes.sizeof(information)))
        cpu = CpuRate(0x1 | 0x4, min(10000, max(1, 10000 * limits.cpu_cores // (os.cpu_count() or 1))))
        _check(api.SetInformationJobObject(handle, 15, ctypes.byref(cpu), ctypes.sizeof(cpu)))
    except BaseException:
        api.CloseHandle(handle)
        raise
    return handle


class ProcessScope:
    def __init__(self, limits: ProcessLimits) -> None:
        if any(type(value) is not int or value < 1 for value in asdict(limits).values()):
            raise ValueError("Process resource limits must be positive integers")
        self.handle = None
        self.directory = None
        self.identity = f"RADE-process-{uuid4().hex}"
        try:
            if os.name == "nt":
                self.handle = _create_windows_job(self.identity, limits)
            elif sys.platform == "linux":
                relative = next(line[3:] for line in Path("/proc/self/cgroup").read_text().splitlines()
                                if line.startswith("0::"))
                parent = Path("/sys/fs/cgroup") / relative.lstrip("/")
                self.directory = parent / self.identity
                self.directory.mkdir()
                settings = {"cpu.max": f"{limits.cpu_cores * 100000} 100000",
                            "memory.max": str(limits.memory_bytes), "memory.swap.max": "0",
                            "memory.oom.group": "1", "pids.max": str(limits.max_processes)}
                for filename, value in settings.items():
                    target = self.directory / filename
                    if not target.exists():
                        raise RuntimeError(f"Required cgroup controller is not delegated: {filename}")
                    target.write_text(value)
                if not (self.directory / "cgroup.kill").exists():
                    raise RuntimeError("cgroup.kill is required for process-tree cleanup")
                self.identity = str(self.directory)
            else:
                raise RuntimeError("Resource-limited commands require Windows Job Objects or Linux cgroup v2")
        except Exception as error:
            if self.directory is not None and self.directory.exists():
                self.directory.rmdir()
            raise RuntimeError(f"Cannot enforce process resource limits: {error}") from error

    def argv(self, command: list[str]) -> list[str]:
        return [sys.executable, str(Path(__file__).with_name("resource_worker.py")), self.identity, *command]

    def close(self) -> None:
        if self.handle is not None:
            _check(_windows_api().CloseHandle(self.handle))
            self.handle = None
        if self.directory is not None:
            (self.directory / "cgroup.kill").write_text("1")
            deadline = time.monotonic() + 2
            while "populated 1" in (self.directory / "cgroup.events").read_text():
                if time.monotonic() >= deadline:
                    raise RuntimeError("Resource-limited process tree did not stop")
                time.sleep(.01)
            self.directory.rmdir()
            self.directory = None


def enter_scope(identity: str) -> None:
    """The bootstrap joins before any user command or authored module executes."""
    if os.name == "nt":
        api = _windows_api()
        handle = _check(api.OpenJobObjectW(0x1, False, identity))  # JOB_OBJECT_ASSIGN_PROCESS
        try:
            _check(api.AssignProcessToJobObject(handle, api.GetCurrentProcess()))
        finally:
            api.CloseHandle(handle)
    else:
        (Path(identity) / "cgroup.procs").write_text(str(os.getpid()))
