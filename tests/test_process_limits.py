import ctypes
import json
import os
import sys
from unittest.mock import patch

import pytest

from agent_core import HostCommandExecutor
from agent_core.execution.resource_limits import ProcessLimits, ProcessScope, _windows_api


@pytest.mark.skipif(os.name != "nt", reason="Windows Job Object integration")
def test_kernel_receives_memory_process_and_cpu_hard_caps():
    limits = ProcessLimits(cpu_cores=1, memory_bytes=128 * 1024 * 1024, max_processes=3)
    scope = ProcessScope(limits)
    try:
        api = _windows_api()
        query = api.QueryInformationJobObject
        query.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong, ctypes.c_void_p]
        query.restype = ctypes.c_int
        cpu = (ctypes.c_ulong * 2)()
        assert query(scope.handle, 15, cpu, ctypes.sizeof(cpu), None)
        assert cpu[0] == 5  # ENABLE | HARD_CAP
        assert cpu[1] == min(10000, max(1, 10000 // (os.cpu_count() or 1)))
    finally:
        scope.close()


@pytest.mark.skipif(os.name != "nt", reason="Windows Job Object integration")
def test_process_tree_memory_and_process_limits_are_enforced_and_children_reaped(tmp_path):
    program = """
import json, subprocess, sys
try:
    block = bytearray(256 * 1024 * 1024)
    memory_limited = False
except MemoryError:
    memory_limited = True
children = []
for _ in range(5):
    try:
        children.append(subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']))
    except OSError:
        break
print(json.dumps({'memory_limited': memory_limited, 'children': [child.pid for child in children]}))
"""
    result = HostCommandExecutor(tmp_path, limits=ProcessLimits(memory_bytes=128 * 1024 * 1024, max_processes=4)).execute(
        (sys.executable, "-c", program), 10,
    )
    assert result.exit_code == 0, result.stderr
    output = json.loads(result.stdout)
    assert output["memory_limited"] is True
    # The scope contains the bootstrap, the command and at most one descendant.
    assert len(output["children"]) == 1
    api = _windows_api()
    api.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
    api.OpenProcess.restype = ctypes.c_void_p
    api.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
    api.WaitForSingleObject.restype = ctypes.c_ulong
    for pid in output["children"]:
        handle = api.OpenProcess(0x100000, False, pid)
        if handle:
            try:
                assert api.WaitForSingleObject(handle, 3000) == 0
            finally:
                api.CloseHandle(handle)


def test_resource_scope_failure_does_not_fall_back_to_unlimited_execution(tmp_path):
    marker = tmp_path / "should-not-exist"
    with patch("agent_core.execution.process.ProcessScope", side_effect=RuntimeError("no delegated cgroup")):
        with pytest.raises(RuntimeError, match="no delegated cgroup"):
            HostCommandExecutor(tmp_path, limits=ProcessLimits()).execute(
                (sys.executable, "-c", f"from pathlib import Path; Path({str(marker)!r}).touch()"),
            )
    assert not marker.exists()


@pytest.mark.skipif(os.name != "nt", reason="Windows Job Object integration")
def test_scientific_libraries_respect_worker_thread_quota(tmp_path, monkeypatch):
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        monkeypatch.setenv(name, "64")
    program = """
import json, os
import numpy as np
from scipy import linalg
from scipy.optimize import minimize
from scipy.sparse import csr_array
from scipy.sparse.csgraph import shortest_path

matrix = np.array([[3., 1.], [1., 2.]])
np.testing.assert_allclose(matrix @ linalg.solve(matrix, [9., 8.]), [9., 8.])
graph = csr_array([[0., 2., 0.], [0., 0., 3.], [0., 0., 0.]])
assert shortest_path(graph, indices=0)[2] == 5
optimum = minimize(lambda x: np.sum((x - 2.) ** 2), [0., 0.], method='BFGS')
assert optimum.success
np.testing.assert_allclose(optimum.x, [2., 2.], atol=1e-5)
print(json.dumps({name: os.environ[name] for name in
                 ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')}))
"""
    result = HostCommandExecutor(tmp_path, limits=ProcessLimits()).execute(
        (sys.executable, "-W", "error", "-c", program), 30,
    )
    assert result.exit_code == 0, result.stderr
    assert not result.timed_out
    assert set(json.loads(result.stdout).values()) == {"1"}
    assert os.environ["OPENBLAS_NUM_THREADS"] == "64"


@pytest.mark.skipif(os.name != "nt", reason="Windows Job Object integration")
def test_descendant_stream_writers_stop_before_spools_are_read(tmp_path):
    marker = tmp_path / "writer-started"
    child = (f"from pathlib import Path; import sys; Path({str(marker)!r}).touch()\n"
             "while True:\n    sys.stderr.write('x' * 8192); sys.stderr.flush()\n")
    program = ("import subprocess, sys, time\nfrom pathlib import Path\n"
               f"subprocess.Popen([sys.executable, '-c', {child!r}])\n"
               "deadline = time.monotonic() + 5\n"
               f"while not Path({str(marker)!r}).exists() and time.monotonic() < deadline: time.sleep(.001)\n"
               "print('finished')\n")
    result = HostCommandExecutor(tmp_path, limits=ProcessLimits()).execute((sys.executable, "-c", program), 10)
    try:
        assert result.exit_code == 0 and not result.timed_out
        assert result.stdout.strip() == "finished" and marker.exists()
    finally:
        for spool in (result.stdout_spool, result.stderr_spool):
            if spool is not None:
                spool.cleanup()


@pytest.mark.parametrize("limits", [ProcessLimits(cpu_cores=0), ProcessLimits(memory_bytes=-1), ProcessLimits(max_processes=True)])
def test_invalid_resource_policy_is_rejected_before_launch(limits):
    with pytest.raises(ValueError):
        ProcessScope(limits)
