"""Seed tiktoken's on-disk cache from the tokenizer files bundled with agent_core.

tiktoken downloads encodings from the network on first use and that request has no
timeout. The container image therefore pre-populates the cache at build time so a
blocked network cannot hang the build or the first model call.
"""

import gzip
import hashlib
import os
from pathlib import Path

URL = "https://openaipublic.blob.core.windows.net/encodings/{}.tiktoken"
ENCODINGS = ("cl100k_base", "o200k_base")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    source = root / "agent_core" / "providers" / "data" / "tokenizers"
    cache = Path(os.environ["TIKTOKEN_CACHE_DIR"])
    cache.mkdir(parents=True, exist_ok=True)
    for name in ENCODINGS:
        key = hashlib.sha1(URL.format(name).encode()).hexdigest()
        (cache / key).write_bytes(gzip.decompress((source / f"{name}.tiktoken.gz").read_bytes()))


if __name__ == "__main__":
    main()
