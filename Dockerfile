# Python 3.13; NumPy/SciPy are available to authored solvers.
# All Python library versions are pinned in uv.lock.
# API libraries: openai==2.54.0, litellm==1.105.0, mcp==2.2.0.
FROM python:3.13.12-slim-bookworm AS build
RUN pip install --no-cache-dir uv==0.10.0
WORKDIR /opt/rade
COPY pyproject.toml uv.lock LICENSE ./
RUN uv sync --frozen --no-dev --no-install-project
COPY agent_core ./agent_core
COPY agent_runtime ./agent_runtime
COPY rade_tasks ./rade_tasks
COPY interfaces ./interfaces
RUN uv sync --frozen --no-dev --no-editable
RUN .venv/bin/python -W error -c "import numpy, scipy; from scipy.optimize import linear_sum_assignment; assert linear_sum_assignment([[-1.0]])[1].tolist() == [0]"
# LiteLLM also uses tiktoken for models outside Core's bundled model catalog.
ENV TIKTOKEN_CACHE_DIR=/opt/rade/tokenizer-cache
RUN .venv/bin/python -c "import tiktoken; tiktoken.get_encoding('cl100k_base'); tiktoken.get_encoding('o200k_base')"

FROM python:3.13.12-slim-bookworm
COPY --from=build /opt/rade/.venv /opt/rade/.venv
COPY --from=build /opt/rade/tokenizer-cache /opt/rade/tokenizer-cache
ENV PATH="/opt/rade/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    LITELLM_LOCAL_MODEL_COST_MAP=True \
    TIKTOKEN_CACHE_DIR=/opt/rade/tokenizer-cache
# Bridge resolves input/ and output/ relative to its working directory.
WORKDIR /
RUN mkdir /input /output /.RADE
COPY run.sh /run.sh
STOPSIGNAL SIGINT
ENTRYPOINT ["bash", "/run.sh"]
