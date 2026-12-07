# Python 3.13; runtime dependencies are pinned in requirements.txt (exported from uv.lock).
# API libraries: openai==2.54.0, litellm==1.105.0, mcp==2.2.0.
FROM python:3.13.12-slim-bookworm AS build
WORKDIR /opt/rade
COPY requirements.txt ./
# pip honors the build host's package index configuration. --timeout keeps an
# unreachable index from holding the build open indefinitely.
RUN python -m venv /opt/rade/.venv \
 && /opt/rade/.venv/bin/pip install --no-cache-dir --timeout 60 --retries 3 -r requirements.txt
COPY agent_core ./agent_core
COPY agent_runtime ./agent_runtime
COPY rade_tasks ./rade_tasks
COPY interfaces ./interfaces
COPY scripts/seed_tokenizer_cache.py ./scripts/seed_tokenizer_cache.py
# LiteLLM also uses tiktoken for models outside Core's bundled model catalog.
ENV TIKTOKEN_CACHE_DIR=/opt/rade/tokenizer-cache
RUN /opt/rade/.venv/bin/python scripts/seed_tokenizer_cache.py \
 && /opt/rade/.venv/bin/python -c "import tiktoken; tiktoken.get_encoding('cl100k_base'); tiktoken.get_encoding('o200k_base')"
RUN /opt/rade/.venv/bin/python -W error -c "import numpy, scipy; from scipy.optimize import linear_sum_assignment; assert linear_sum_assignment([[-1.0]])[1].tolist() == [0]"

FROM python:3.13.12-slim-bookworm
COPY --from=build /opt/rade/.venv /opt/rade/.venv
COPY --from=build /opt/rade/agent_core /opt/rade/agent_core
COPY --from=build /opt/rade/agent_runtime /opt/rade/agent_runtime
COPY --from=build /opt/rade/rade_tasks /opt/rade/rade_tasks
COPY --from=build /opt/rade/interfaces /opt/rade/interfaces
COPY --from=build /opt/rade/tokenizer-cache /opt/rade/tokenizer-cache
ENV PATH="/opt/rade/.venv/bin:$PATH" \
    PYTHONPATH="/opt/rade" \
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
