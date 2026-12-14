"""Build the contest source ZIP with Linux wheels for the Dockerfile's Python."""

import argparse
import hashlib
import subprocess
import tomllib
from datetime import datetime
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
WHEELS = ROOT / "wheelhouse"
SOURCES = (
    "Dockerfile", ".dockerignore", "requirements.txt", "pyproject.toml", "uv.lock",
    "LICENSE", "run.sh", "scripts/seed_tokenizer_cache.py",
    "agent_core", "agent_runtime", "rade_tasks", ":(glob)interfaces/*.py",
    "interfaces/bridge", "interfaces/gui/__init__.py",
)


def prepare_wheels() -> list[Path]:
    # Evaluate platform markers inside the target image, including on Windows hosts.
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    image = next(line.split()[1] for line in dockerfile.splitlines() if line.startswith("FROM "))
    WHEELS.mkdir(exist_ok=True)
    subprocess.run([
        "docker", "run", "--rm", "--platform", "linux/amd64",
        "--mount", f"type=bind,source={ROOT / 'requirements.txt'},target=/requirements.txt,readonly",
        "--mount", f"type=bind,source={WHEELS},target=/wheelhouse",
        image, "python", "-m", "pip", "download", "--disable-pip-version-check",
        "--only-binary=:all:", "-r", "/requirements.txt", "-d", "/wheelhouse",
    ], check=True)

    with (ROOT / "uv.lock").open("rb") as lock:
        packages = tomllib.load(lock)["package"]
    hashes = {
        wheel["url"].rsplit("/", 1)[-1]: wheel["hash"]
        for package in packages for wheel in package.get("wheels", [])
    }
    wheels = sorted(WHEELS.glob("*.whl"))
    for path in wheels:
        with path.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        if f"sha256:{digest}" != hashes.get(path.name):
            raise ValueError(f"Wheel checksum differs from uv.lock: {path}")
    return wheels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("team", help="Team name for the ZIP filename")
    args = parser.parse_args()
    files = subprocess.check_output(
        ["git", "ls-files", "-z", "--", *SOURCES], cwd=ROOT,
    ).decode("utf-8").rstrip("\0").split("\0")
    wheels = prepare_wheels()
    output = ROOT / "tmp" / "pkg" / f"{args.team}_代码_{datetime.now():%Y%m%d%H%M%S}.zip"
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "x", compression=ZIP_DEFLATED) as archive:
        for name in files:
            archive.write(ROOT / name, name)
        for wheel in wheels:
            archive.write(wheel, wheel.relative_to(ROOT), compress_type=ZIP_STORED)
    print(f"{output} ({len(wheels)} wheels, {output.stat().st_size / 1024**2:.1f} MiB)")


if __name__ == "__main__":
    main()
