"""Scan distributable text files without printing possible secret values."""

from __future__ import annotations

import re
import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SKIP_DIRS = {"review", "__pycache__", ".git", ".venv", "venv", ".pytest_cache",
             "node_modules", "dist", "build"}
SKIP_SUFFIX = {".png", ".jpg", ".jpeg", ".gif", ".whl", ".zip", ".sqlite3", ".db"}
PATTERNS = {
    "openai_style_key": re.compile(rb"\bsk-[A-Za-z0-9_-]{20,}\b"),
    "bearer_token": re.compile(rb"\bBearer\s+[A-Za-z0-9._~+/-]{24,}\b", re.I),
    "basic_token": re.compile(rb"\bBasic\s+[A-Za-z0-9+/]{24,}={0,2}\b", re.I),
    "private_url_credential": re.compile(rb"https?://[^\s/@:]+:[^\s/@]+@", re.I),
}
SYNTHETIC_TEST_KEY_HASHES = {
    "b36997a1f7fd3e392e15a4c8b291a5139b581c02b1258dec3f1566d9de8ba4cf",
    "fd4931c46577757c2d3812056683aeee51a2e4b7bee834e3e386e56771e22977",
}


def scan() -> dict[str, list[str]]:
    findings = {label: [] for label in PATTERNS}
    for path in ROOT.rglob("*"):
        if not path.is_file() or any(part in SKIP_DIRS for part in path.relative_to(ROOT).parts):
            continue
        if path.suffix.lower() in SKIP_SUFFIX:
            continue
        if path.name == ".env":
            findings.setdefault("forbidden_env_file", []).append(path.relative_to(ROOT).as_posix())
            continue
        data = path.read_bytes()
        if len(data) > 2_000_000:
            continue
        for label, pattern in PATTERNS.items():
            matches = list(pattern.finditer(data))
            if label == "openai_style_key" and path.relative_to(ROOT).as_posix() == "tests/test_graph_extractor.py":
                matches = [match for match in matches if hashlib.sha256(match.group()).hexdigest()
                           not in SYNTHETIC_TEST_KEY_HASHES]
            if matches:
                findings[label].append(path.relative_to(ROOT).as_posix())
    return findings


if __name__ == "__main__":
    results = scan()
    print("Known synthetic GraphExtractor test credentials: allowlisted by exact SHA-256")
    for label, paths in results.items():
        print(f"{label}: {len(paths)} file(s)")
        for path in paths:
            print("  " + path)
    raise SystemExit(1 if any(results.values()) else 0)
