"""Optional deadline shared by nested, read-only graph verification calls."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from contextvars import ContextVar
from time import monotonic


_deadline: ContextVar[float | None] = ContextVar("rade_graph_read_deadline", default=None)


class ReadDeadlineExceeded(TimeoutError):
    """The caller's read budget expired before a trustworthy result existed."""


@contextmanager
def read_deadline(value: float):
    token = _deadline.set(value)
    try:
        yield
    finally:
        _deadline.reset(token)


def remaining() -> float | None:
    value = _deadline.get()
    if value is None:
        return None
    seconds = value - monotonic()
    if seconds <= 0:
        raise ReadDeadlineExceeded("graph_read_deadline_exceeded")
    return seconds


def check_deadline() -> None:
    remaining()


def connect_readonly(uri: str, *, timeout: float, **kwargs) -> sqlite3.Connection:
    """Bound SQLite's lock wait and VM work by the active read deadline."""
    left = remaining()
    # A read-only knowledge lookup can safely fail closed on lock contention.
    # A one-millisecond busy wait cannot consume a later stage's entire budget.
    wait = timeout if left is None else min(timeout, left, 0.001)
    db = sqlite3.connect(uri, uri=True, timeout=wait, **kwargs)
    try:
        if left is not None:
            db.execute("PRAGMA busy_timeout=1")
            target = _deadline.get()
            db.set_progress_handler(lambda: int(monotonic() >= target), 100)
        return db
    except BaseException:
        db.close()
        raise
