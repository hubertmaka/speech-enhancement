# Author: Hubert Mąka
# Copyright (c) 2026 Hubert Mąka
#
# SPDX-License-Identifier: MIT
# Licensed under the MIT License. See the LICENSE file in the project root
# for the full license text.

"""Runnable MelReGAN training script.

Thin wrapper around :func:`src.mel_regan.train.main` so the training run
can be launched with a plain ``python train/train_melregan.py`` without
remembering the module path.

Example:
    python train/train_melregan.py \\
        --train-root /data/ears-wham/train \\
        --valid-root /data/ears-wham/valid \\
        --resume-from checkpoints/last.ckpt
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running this file directly (``python train/train_melregan.py``).
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.mel_regan.train import main


if __name__ == "__main__":
    main()
