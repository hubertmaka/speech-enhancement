#!/usr/bin/env bash
# Author: Hubert Mąka
# Copyright (c) 2026 Hubert Mąka
# SPDX-License-Identifier: MIT
#
# Enhance a single audio file or a whole directory with MelReGAN + HiFi-GAN.
#
# Usage:
#   bash scripts/enhance.sh <input-file-or-dir> [extra args passed to the Python CLI]
#
# Environment variables (all optional):
#   OUTPUT        Output file (single input) or output directory.
#   CKPT          Generator checkpoint            [checkpoints/melregan/generator.pt]
#   DEVICE        auto | cpu | cuda | cuda:0 | mps                          [auto]
#   SPECTROGRAMS  1 to render noisy/enhanced(/clean) spectrogram PNGs          [0]
#   SPEC_DIR      Directory for the PNG figures      [<output-dir>/spectrograms]
#   CLEAN         Clean reference file or directory (spectrograms only)
#   SEG_BATCH     Segments per generator forward pass                          [8]
#   SEGMENT_SEC   Segment length in seconds                                [2.096]
#   OVERLAP_SEC   Segment overlap in seconds                               [0.384]
#   G_FILTERS     Generator base filter count                                [128]
#   RUNNER        auto | uv | python  -- how to launch the interpreter      [auto]
#   PYTHON_BIN    Explicit interpreter (implies RUNNER=python)
#
# Examples:
#   bash scripts/enhance.sh recordings/noisy.wav
#   OUTPUT=clean.wav SPECTROGRAMS=1 bash scripts/enhance.sh recordings/noisy.wav
#   OUTPUT=enhanced/ SPECTROGRAMS=1 CLEAN=data/clean bash scripts/enhance.sh data/noisy
#   DEVICE=cpu bash scripts/enhance.sh data/noisy --skip-existing

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [[ $# -lt 1 ]]; then
    echo "Usage: bash scripts/enhance.sh <input-file-or-dir> [extra args]" >&2
    exit 2
fi

INPUT="$1"
shift

CKPT="${CKPT:-checkpoints/melregan/generator.pt}"
DEVICE="${DEVICE:-auto}"
SEG_BATCH="${SEG_BATCH:-8}"
SEGMENT_SEC="${SEGMENT_SEC:-2.096}"
OVERLAP_SEC="${OVERLAP_SEC:-0.384}"
G_FILTERS="${G_FILTERS:-128}"
SPECTROGRAMS="${SPECTROGRAMS:-0}"
RUNNER="${RUNNER:-auto}"

# Pick an interpreter: an explicit PYTHON_BIN wins, then uv (which keeps the
# locked environment in sync), then the project venv, then whatever python3
# is on PATH.
RUN_CMD=()
if [[ -n "${PYTHON_BIN:-}" ]]; then
    RUN_CMD=("$PYTHON_BIN")
elif [[ "$RUNNER" == "uv" ]]; then
    RUN_CMD=(uv run python)
elif [[ "$RUNNER" == "python" ]]; then
    if [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
        RUN_CMD=("$REPO_ROOT/.venv/bin/python")
    else
        RUN_CMD=(python3)
    fi
elif command -v uv >/dev/null 2>&1; then
    RUN_CMD=(uv run python)
elif [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
    RUN_CMD=("$REPO_ROOT/.venv/bin/python")
else
    RUN_CMD=(python3)
fi

ARGS=(
    "$INPUT"
    --checkpoint "$CKPT"
    --device "$DEVICE"
    --segment-batch-size "$SEG_BATCH"
    --segment-sec "$SEGMENT_SEC"
    --overlap-sec "$OVERLAP_SEC"
    --g-filters "$G_FILTERS"
)

if [[ -n "${OUTPUT:-}" ]]; then
    ARGS+=(--output "$OUTPUT")
fi
if [[ "$SPECTROGRAMS" != "0" ]]; then
    ARGS+=(--spectrograms)
fi
if [[ -n "${SPEC_DIR:-}" ]]; then
    ARGS+=(--spectrogram-dir "$SPEC_DIR")
fi
if [[ -n "${CLEAN:-}" ]]; then
    ARGS+=(--clean "$CLEAN")
fi

echo "=========================================="
echo "[$(date '+%H:%M:%S')] MelReGAN enhancement"
echo "  runner : ${RUN_CMD[*]}"
echo "  input  : $INPUT"
echo "  output : ${OUTPUT:-<default>}"
echo "  device : $DEVICE"
echo "=========================================="

exec "${RUN_CMD[@]}" scripts/enhance.py "${ARGS[@]}" ${@+"$@"}
