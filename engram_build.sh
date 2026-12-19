#!/usr/bin/env bash
# Launch the Engramer repo-memory generator (tools/engram/main.py).
#
# Usage:
#   ./engram_build.sh <local-repo-path> [--tokenizer PATH_OR_HF_ID] [--include-machine-spec|--no-machine-spec] [--out DIR]
#
# Example:
#   ./engram_build.sh C:/Users/owner/Documents/GitHub/komga-Lite

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python3}"
command -v "$PYTHON" >/dev/null 2>&1 || PYTHON=python
exec "$PYTHON" "$SCRIPT_DIR/tools/engram/main.py" "$@"