#!/usr/bin/env bash
set -euo pipefail
exec python -m interfaces.contest "$@"
