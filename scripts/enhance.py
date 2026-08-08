# Author: Hubert Mąka
# Copyright (c) 2026 Hubert Mąka
#
# SPDX-License-Identifier: MIT
# Licensed under the MIT License. See the LICENSE file in the project root
# for the full license text.

"""Runnable MelReGAN enhancement script.

Thin wrapper around :func:`src.mel_regan.enhance.main` so a file or a whole
directory can be denoised with a plain ``python scripts/enhance.py`` (or
``uv run python scripts/enhance.py``) without remembering the module path.

Examples:
    python scripts/enhance.py noisy.wav
    python scripts/enhance.py noisy.wav -o clean.wav --spectrograms
    python scripts/enhance.py recordings/ -o enhanced/ --spectrograms --clean references/
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running this file directly (``python scripts/enhance.py``).
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.mel_regan.enhance import main

if __name__ == "__main__":
    raise SystemExit(main())
