"""Static Dockerfile checks; not a substitute for Docker build and run."""

from pathlib import Path


root = Path(__file__).resolve().parents[2]
dockerfile = (root / "release" / "Dockerfile").read_text(encoding="utf-8")
required = (
    "FROM python:3.12.12-slim-bookworm",
    "uv sync --frozen --no-dev --no-editable",
    'USER rade',
    'ENTRYPOINT ["python", "/app/release/contest_entrypoint.py"]',
    "COPY pyproject.toml uv.lock README.md LICENSE ./",
)
assert all(item in dockerfile for item in required)
assert "COPY . " not in dockerfile and "RADE_API_KEY=" not in dockerfile
assert (root / "uv.lock").is_file()
print("Dockerfile static checks: PASS")
print("Docker build/run: NOT RUN by this script")
