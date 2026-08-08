# Author: Hubert Mąka
# Copyright (c) 2026 Hubert Mąka
#
# SPDX-License-Identifier: MIT
# Licensed under the MIT License. See the LICENSE file in the project root
# for the full license text.

"""Spectrogram-domain losses used to train MelReGAN.

Two losses are provided:

* :class:`MaskedSpectralLoss` weights the L1 magnitude error by a per-sample
  mask that emphasises silent regions, and complements it with a
  linear-domain spectral convergence term.
* :class:`SpectrogramLoss` is the simpler, un-masked variant used in the
  final MelReGAN configuration (a plain L1 on the normalised dB
  representation plus batch-wise spectral convergence).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.configs import AudioPreprocessorConfig


class MaskedSpectralLoss(nn.Module):
    """Threshold-masked L1 magnitude loss plus linear spectral convergence."""

    def __init__(self, scaler: nn.Module, cfg: AudioPreprocessorConfig) -> None:
        super().__init__()
        self.scaler = scaler
        self.cfg = cfg
        self.factor = 20.0 if self.cfg.spec_type == "amplitude" else 10.0
        self.threshold = self.cfg.mask_loss_threshold
        self.mask_weight = self.cfg.mask_loss_weight
        self.log_conversion = torch.log(torch.tensor(10.0)) / self.factor

    def forward(
        self, pred_norm: torch.Tensor, target_norm: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        threshold = (
            torch.max(target_norm.reshape(target_norm.size(0), -1), dim=1)[0]
            * self.threshold
        )
        threshold = threshold.reshape(-1, 1, 1, 1)

        mask = torch.ones_like(target_norm)
        mask[target_norm < threshold] = self.mask_weight

        l1_diff = torch.abs(pred_norm - target_norm)
        l_mag = torch.mean(l1_diff * mask)

        pred_db = self.scaler.denormalize(pred_norm)
        target_db = self.scaler.denormalize(target_norm)

        pred_lin = torch.exp(pred_db * self.log_conversion)
        target_lin = torch.exp(target_db * self.log_conversion)

        diff = target_lin - pred_lin
        numerator = torch.sqrt(torch.sum(diff * diff) + 1e-12)
        denominator = torch.sqrt(torch.sum(target_lin * target_lin) + 1e-12)
        l_sc = numerator / denominator
        return l_mag, l_sc


class SpectrogramLoss(nn.Module):
    """L1 magnitude loss plus batch-wise linear spectral convergence.

    Predictions are clamped to the normaliser's valid range before being
    inverted, which prevents ``exp`` from overflowing on early untrained
    outputs.
    """

    def __init__(self, scaler: nn.Module, cfg: AudioPreprocessorConfig) -> None:
        super().__init__()
        self.scaler = scaler
        self.factor = 20.0 if cfg.spec_type == "amplitude" else 10.0
        self.log_conversion = torch.log(torch.tensor(10.0)) / self.factor

    def forward(
        self, pred_norm: torch.Tensor, target_norm: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        l_mag = F.l1_loss(pred_norm, target_norm)

        pred_norm_safe = torch.clamp(pred_norm, -1.0, 1.0)

        pred_db = self.scaler.denormalize(pred_norm_safe)
        target_db = self.scaler.denormalize(target_norm)

        pred_lin = torch.exp(pred_db * self.log_conversion)
        target_lin = torch.exp(target_db * self.log_conversion)

        diff = target_lin - pred_lin
        numerator = torch.norm(diff, p="fro", dim=(2, 3))
        denominator = torch.norm(target_lin, p="fro", dim=(2, 3))
        l_sc = torch.mean(numerator / (denominator + 1e-7))
        return l_mag, l_sc


# Backwards-compatible alias for the previous class name.
RobustSpectrogramLoss = SpectrogramLoss
