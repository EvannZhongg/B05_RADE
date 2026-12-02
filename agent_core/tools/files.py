"""Filesystem operations shared by workspace writing tools."""

import errno
import os
import stat
from pathlib import Path

from ..atomic import atomic_write_bytes
from ..path_utils import path_for_comparison


def write_file_bytes(path: Path, data: bytes) -> None:
    mode = stat.S_IMODE(path.stat().st_mode) if path.exists() else None
    atomic_write_bytes(path, data, mode=mode)


def missing_parent_directories(path: Path, workspace_path: Path) -> list[Path]:
    """Validate the complete parent chain before returning directories to create."""
    workspace_comparison = path_for_comparison(workspace_path)
    missing: list[Path] = []
    current = path.parent

    while current != workspace_path:
        try:
            path_for_comparison(current).relative_to(workspace_comparison)
        except ValueError as error:
            raise ValueError(
                "workspace path must stay within the workspace"
            ) from error

        if current.exists():
            if not current.is_dir():
                raise NotADirectoryError(
                    errno.ENOTDIR, os.strerror(errno.ENOTDIR), str(current),
                )
            break
        missing.append(current)
        current = current.parent

    missing.reverse()
    return missing


def write_workspace_text(
    path: Path,
    workspace_path: Path,
    content: str,
    *,
    overwrite: bool,
) -> tuple[bool, list[Path], int]:
    """Write UTF-8 text atomically, creating missing parents inside the workspace."""
    existed = path.exists()
    if existed and not overwrite:
        raise ValueError(
            "file already exists; use an edit tool or set overwrite=true"
        )
    directories = missing_parent_directories(path, workspace_path)
    for directory in directories:
        directory.mkdir()
    data = content.encode("utf-8")
    write_file_bytes(path, data)
    return existed, directories, len(data)


def replace_unique_text(path: Path, old_text: str, new_text: str) -> None:
    """Replace one exact text occurrence, rejecting missing or repeated matches."""
    content = path.read_bytes().decode("utf-8")
    occurrences = content.count(old_text)
    if occurrences == 0:
        raise ValueError("old_text was not found in the file")
    if occurrences > 1:
        raise ValueError(
            f"old_text appears {occurrences} times; it must be unique"
        )
    write_file_bytes(
        path, content.replace(old_text, new_text, 1).encode("utf-8")
    )
