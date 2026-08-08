# Author: Hubert Mąka
# Copyright (c) 2026 Hubert Mąka
#
# SPDX-License-Identifier: MIT
# Licensed under the MIT License. See the LICENSE file in the project root
# for the full license text.

"""Configuration dataclasses used across the audio enhancement pipeline.

Each dataclass is a plain configuration container consumed by dataset,
preprocessing, and training utilities. Groupings mirror the stages of the
pipeline: dataset mixing, spectrogram preprocessing, normalisation,
augmentation, and training strategies.
"""

from dataclasses import dataclass
from typing import Literal


@dataclass
class MixingAudioDatasetConfig:
    """Runtime parameters for on-the-fly noisy/clean audio mixing."""

    sample_rate: int
    segment_sec: float
    overlap: float
    min_snr: float
    max_snr: float
    skip_ratio: int


@dataclass
class AudioPreprocessorConfig:
    """Parameters for STFT / mel-spectrogram computation and target shape."""

    sample_rate: int
    n_fft: int
    window_length: int
    hop_length: int
    n_mels: int
    top_db: int
    mask_loss_threshold: float
    mask_loss_weight: float
    max_spec_shapes: tuple[int, int]
    spec_type: Literal["amplitude", "power"] = "amplitude"
    mel_scale: Literal["htk", "slaney"] = "htk"


@dataclass
class NormalizerConfig:
    """Fixed dB-range normalisation parameters."""

    min_db: float = -80.0
    max_db: float = 0.0
    scale_type: Literal["-1_1", "0_1"] = "-1_1"
    std: float = 1.0
    mean: float = 0.0


@dataclass
class AudioAugmentorConfig:
    """Spectrogram augmentation parameters (SpecAugment-style masking)."""

    time_mask_secs: float
    freq_mask_bins: int | None = None


@dataclass
class MelReGANTrainConfig:
    """Training hyperparameters for the MelReGAN model."""

    batch_size: int
    num_workers: int
    max_epochs: int
    learning_rate: float
    lambda_mag: float
    lambda_sc: float
    discriminator_train_freq: int
    label_smoothing: float
    warmup_epochs: int
    g_filters: int
    d_filters: int
    g_input_channels: int
    d_input_channels: int


@dataclass
class MelReGANInferenceConfig:
    """Parameters controlling segmented inference over full-length audio."""

    segment_sec: float = 2.096
    overlap_sec: float = 0.384
    g_filters: int = 128
    segment_batch_size: int = 8
    hifigan_source: str = "speechbrain/tts-hifigan-libritts-16kHz"
    hifigan_savedir: str = "pretrained_models/speechbrain-hifigan-16k"


@dataclass
class Pix2PixTrainConfig:
    """Training hyperparameters for the Pix2Pix baseline."""

    batch_size: int
    num_workers: int
    max_epochs: int
    learning_rate: float
    lambda_recon: float


@dataclass
class LinearMelReGANTrainConfig:
    """Training hyperparameters for the linear (STFT) MelReGAN variant."""

    batch_size: int
    num_workers: int
    max_epochs: int
    learning_rate: float
    lambda_mag: float
    lambda_sc: float
    discriminator_train_freq: int
    g_filters: int
    d_filters: int
    d_input_channels: int


# Backward-compatible aliases for the previous names kept for a smooth
# transition; new code should prefer the corrected names above.
AudioAugumentorConfig = AudioAugmentorConfig
MelMelReGANTrainConfig = MelReGANTrainConfig
