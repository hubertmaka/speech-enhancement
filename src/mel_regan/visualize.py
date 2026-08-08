# Author: Hubert Mąka
# Copyright (c) 2026 Hubert Mąka
#
# SPDX-License-Identifier: MIT
# Licensed under the MIT License. See the LICENSE file in the project root
# for the full license text.

"""Rendering of noisy / enhanced / clean log-mel spectrogram comparisons.

Used by the enhancement CLI (``--spectrograms``) to produce a single PNG per
processed file. Spectrograms are computed with the same mel front-end the
model was trained on, so the figure shows exactly what the generator sees.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.configs import AudioPreprocessorConfig  # noqa: E402
from src.datasets import AudioToDBScaler, MelSpectrogramProcessor  # noqa: E402


class MelSpectrogramRenderer:
    """Compute and plot dB-scale mel spectrograms of full-length waveforms."""

    def __init__(
        self,
        audio_cfg: AudioPreprocessorConfig,
        device: torch.device | str = "cpu",
        cmap: str = "magma",
    ) -> None:
        self.cfg = audio_cfg
        self.device = torch.device(device)
        self.cmap = cmap
        self.processor = MelSpectrogramProcessor(config=audio_cfg).to(self.device)
        self.scale_converter = AudioToDBScaler(audio_cfg).to(self.device)

    @torch.no_grad()
    def to_db(self, waveform: np.ndarray) -> np.ndarray:
        """Return the ``(n_mels, frames)`` dB-scale mel spectrogram of ``waveform``."""
        tensor = torch.from_numpy(np.ascontiguousarray(waveform, dtype=np.float32))
        tensor = tensor.unsqueeze(0).to(self.device)
        spec = self.scale_converter(self.processor(tensor))
        return spec.squeeze().detach().cpu().numpy()

    def render(
        self,
        panels: list[tuple[str, np.ndarray]],
        output_path: str | Path,
        title: str | None = None,
        dpi: int = 200,
    ) -> Path:
        """Write a stacked spectrogram figure, one row per ``(label, waveform)`` panel.

        All panels share the ``[-top_db, 0]`` colour scale so brightness is
        directly comparable between rows.
        """
        if not panels:
            raise ValueError("At least one panel is required.")

        specs = [(label, self.to_db(waveform)) for label, waveform in panels]
        frames_per_second = self.cfg.sample_rate / self.cfg.hop_length
        max_frames = max(spec.shape[-1] for _, spec in specs)

        fig, axes = plt.subplots(
            len(specs),
            1,
            figsize=(12, 2.8 * len(specs)),
            squeeze=False,
            sharex=True,
        )
        axes = axes[:, 0]

        plot_kwargs = {
            "origin": "lower",
            "aspect": "auto",
            "cmap": self.cmap,
            "vmin": -float(self.cfg.top_db),
            "vmax": 0.0,
            "interpolation": "nearest",
        }

        image = None
        for ax, (label, spec) in zip(axes, specs):
            image = ax.imshow(
                spec,
                extent=(0.0, spec.shape[-1] / frames_per_second, 0, spec.shape[0]),
                **plot_kwargs,
            )
            ax.set_title(label, fontsize=12, fontweight="bold", loc="left")
            ax.set_ylabel("Mel bin")
            ax.set_xlim(0.0, max_frames / frames_per_second)

        axes[-1].set_xlabel("Time [s]")
        colorbar = fig.colorbar(image, ax=list(axes), fraction=0.025, pad=0.02)
        colorbar.set_label("Magnitude [dB]")

        if title:
            fig.suptitle(title, fontsize=14, y=0.99)

        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(destination, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        return destination
