#!/usr/bin/env bash
# Author: Hubert Mąka
# Copyright (c) 2026 Hubert Mąka
# SPDX-License-Identifier: MIT
#
# Enhance a single audio file or a whole directory with MelReGAN + HiFi-GAN.
#
# Usage:
#   bash scripts/enhance.sh [wrapper options] <input-file-or-dir> [CLI options]
#
# Wrapper options (consumed here, everything else is forwarded verbatim to
# scripts/enhance.py):
#   --runner auto|uv|python   How to launch the interpreter               [auto]
#   --python-bin PATH         Explicit interpreter (implies --runner python)
#   -h, --help                Show this help plus the full Python CLI help
#
# Examples:
#   bash scripts/enhance.sh recordings/noisy.wav
#   bash scripts/enhance.sh recordings/noisy.wav --output clean.wav --spectrograms
#   bash scripts/enhance.sh data/noisy --output enhanced/ --spectrograms --clean data/clean
#   bash scripts/enhance.sh data/noisy --device cpu --skip-existing
#   bash scripts/enhance.sh --runner uv data/noisy --output enhanced/

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

RUNNER="auto"
PYTHON_BIN=""
SHOW_HELP=0
ARGS=()

usage() {
    sed -n '6,22p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

require_value() {
    if [[ $2 -lt 2 ]]; then
        echo "Missing value for $1" >&2
        exit 2
    fi
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --runner)
            require_value "$1" $#
            RUNNER="$2"
            shift 2
            ;;
        --runner=*)
            RUNNER="${1#*=}"
            shift
            ;;
        --python-bin)
            require_value "$1" $#
            PYTHON_BIN="$2"
            shift 2
            ;;
        --python-bin=*)
            PYTHON_BIN="${1#*=}"
            shift
            ;;
        -h | --help)
            SHOW_HELP=1
            shift
            ;;
        --)
            shift
            while [[ $# -gt 0 ]]; do
                ARGS+=("$1")
                shift
            done
            ;;
        *)
            ARGS+=("$1")
            shift
            ;;
    esac
done

# Pick an interpreter: an explicit --python-bin wins, then uv (which keeps the
# locked environment in sync), then the project venv, then whatever python3
# is on PATH.
RUN_CMD=()
if [[ -n "$PYTHON_BIN" ]]; then
    RUN_CMD=("$PYTHON_BIN")
elif [[ "$RUNNER" == "uv" ]]; then
    RUN_CMD=(uv run python)
elif [[ "$RUNNER" == "python" ]]; then
    if [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
        RUN_CMD=("$REPO_ROOT/.venv/bin/python")
    else
        RUN_CMD=(python3)
    fi
elif [[ "$RUNNER" != "auto" ]]; then
    echo "Unknown --runner value: $RUNNER (expected auto, uv, or python)" >&2
    exit 2
elif command -v uv > /dev/null 2>&1; then
    RUN_CMD=(uv run python)
elif [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
    RUN_CMD=("$REPO_ROOT/.venv/bin/python")
else
    RUN_CMD=(python3)
fi

if [[ $SHOW_HELP -eq 1 ]]; then
    usage
    echo
    exec "${RUN_CMD[@]}" scripts/enhance.py --help
fi

if [[ ${#ARGS[@]} -eq 0 ]]; then
    usage >&2
    exit 2
fi

echo "=========================================="
echo "[$(date '+%H:%M:%S')] MelReGAN enhancement"
echo "  runner : ${RUN_CMD[*]}"
echo "  args   : ${ARGS[*]}"
echo "=========================================="

exec "${RUN_CMD[@]}" scripts/enhance.py "${ARGS[@]}"
