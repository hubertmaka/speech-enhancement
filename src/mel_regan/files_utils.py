# Author: Hubert Mąka
# Copyright (c) 2026 Hubert Mąka
#
# SPDX-License-Identifier: MIT
# Licensed under the MIT License. See the LICENSE file in the project root
# for the full license text.

"""Filesystem helpers for building EARS-WHAM training file lists."""

from __future__ import annotations

import os


def create_filepaths(
    root_dir: str,
    subset: str | None = None,
    extension: str = ".wav",
) -> dict[str, list[str]]:
    """Return sorted noisy/clean file lists from an EARS-WHAM subset directory.

    The expected layout is::

        <root_dir>/[<subset>/]{noisy,clean}/<speaker>/<file>.wav

    ``subset`` is optional; when omitted, ``root_dir`` is assumed to already
    point to the directory containing the ``noisy/`` and ``clean/`` sub-trees.
    """
    subset_path = os.path.join(root_dir, subset) if subset else root_dir
    noisy_dir = os.path.join(subset_path, "noisy")
    clean_dir = os.path.join(subset_path, "clean")

    def _files_from(root: str) -> list[str]:
        collected: list[str] = []
        for speaker in sorted(os.listdir(root)):
            speaker_dir = os.path.join(root, speaker)
            if not os.path.isdir(speaker_dir):
                continue
            collected.extend(
                os.path.join(speaker_dir, f)
                for f in os.listdir(speaker_dir)
                if f.endswith(extension)
            )
        return sorted(collected)

    return {
        "noisy": _files_from(noisy_dir),
        "clean": _files_from(clean_dir),
    }
