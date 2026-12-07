"""Keep pytest and its child processes in the checkout's ignored temp area."""

import os
from pathlib import Path
import tempfile
from unittest.mock import patch

import pytest


def pytest_configure(config):
    # xdist needs a writable temp root before fixtures and test collection run.
    root = Path(__file__).resolve().parent / "tmp"
    root.mkdir(exist_ok=True)
    environment = pytest.MonkeyPatch()
    config.add_cleanup(environment.undo)
    for name in ("TEMP", "TMP", "TMPDIR"):
        environment.setenv(name, str(root))
    environment.setattr(tempfile, "tempdir", str(root))
    # Protocol subprocesses are decoded as UTF-8, including on Windows.
    environment.setenv("PYTHONIOENCODING", "utf-8")
    # HTTP fixtures bind loopback; preserve other proxy exclusions.
    for name in ("NO_PROXY", "no_proxy"):
        exclusions = list(filter(None, os.environ.get(name, "").split(",")))
        for host in ("127.0.0.1", "localhost"):
            if host not in exclusions:
                exclusions.append(host)
        environment.setenv(name, ",".join(exclusions))


@pytest.fixture(autouse=True)
def isolate_environment():
    # Runtime dotenv reloads write os.environ directly, outside monkeypatch.
    with patch.dict(os.environ):
        yield
