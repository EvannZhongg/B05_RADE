FROM python:3.12.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_PROJECT_ENVIRONMENT=/opt/rade-venv \
    PATH=/opt/rade-venv/bin:$PATH

WORKDIR /app

# The lock is the dependency authority. No model key or user database is
# copied into the image; those are provided at container run time.
RUN python -m pip install --no-cache-dir uv==0.9.5
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY agent_core/ agent_core/
COPY agent_runtime/ agent_runtime/
COPY rade_tasks/ rade_tasks/
COPY rade_memory/ rade_memory/
COPY interfaces/ interfaces/
COPY release/ release/
RUN uv sync --frozen --no-dev --no-editable

RUN mkdir -p /input /output /state && \
    useradd --uid 10001 --create-home rade && \
    chown -R rade:rade /app /input /output /state
USER rade

ENTRYPOINT ["python", "/app/release/contest_entrypoint.py"]
CMD ["--input-dir", "/input", "--output-dir", "/output", "--config-dir", "/state", "--mode", "both"]
