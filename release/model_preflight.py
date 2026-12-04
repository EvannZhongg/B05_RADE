"""Redacted preflight for the existing OpenAI-compatible contest provider."""

from __future__ import annotations

import argparse
import json
import os
from urllib.parse import urlsplit

from agent_core.providers import OpenAIProvider


def inspect_model_configuration(environment: dict[str, str] | None = None) -> dict[str, object]:
    env = os.environ if environment is None else environment
    names = ("RADE_MODEL", "RADE_BASE_URL", "RADE_API_KEY")
    missing = [name for name in names if not env.get(name)]
    if missing:
        return {"status": "BLOCKED", "code": "REAL_MODEL_CONFIG_MISSING",
                "missing": missing, "provider_constructed": False,
                "network_request_executed": False}
    model = env["RADE_MODEL"]
    url = env["RADE_BASE_URL"]
    parsed = urlsplit(url)
    if (not model.strip() or any(char.isspace() for char in model)
            or parsed.scheme != "https" or not parsed.hostname
            or parsed.username or parsed.password or parsed.fragment):
        return {"status": "FAIL", "code": "MODEL_CONFIGURATION_INVALID",
                "provider_constructed": False, "network_request_executed": False}
    try:
        context = int(env.get("RADE_MAX_CONTEXT_TOKENS", "32768"))
        if context < 1:
            raise ValueError
        provider = OpenAIProvider(model=model, base_url=url, api_key=env["RADE_API_KEY"],
                                  max_context_tokens=context, api="chat_completions",
                                  request_timeout_seconds=30, max_retries=0)
        assert provider.max_context_tokens == context
    except (ValueError, TypeError, AssertionError):
        return {"status": "FAIL", "code": "PROVIDER_CONSTRUCTION_FAILED",
                "provider_constructed": False, "network_request_executed": False}
    return {"status": "PASS", "code": "MODEL_CONFIGURATION_READY",
            "provider_constructed": True, "network_request_executed": False,
            "model": model, "context_tokens": context}


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect RADE model configuration without printing secrets")
    parser.parse_args()
    result = inspect_model_configuration()
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["status"] == "PASS" else 2 if result["status"] == "BLOCKED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
