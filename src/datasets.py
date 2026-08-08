# Author: Hubert Mąka
# Copyright (c) 2026 Hubert Mąka
#
# SPDX-License-Identifier: MIT
# Licensed under the MIT License. See the LICENSE file in the project root
# for the full license text.

"""Audio datasets, spectrogram processors, scalers, and the training pipeline.

This module provides the core building blocks used at both training and
inference time:

* ``AudioLoader`` streams window pairs of noisy and clean audio.
* ``SpectrogramProcessor`` subclasses convert waveforms to spectrograms.
* ``Scaler`` subclasses convert between magnitude, dB, and HiFi-GAN log
  scales.
* ``Normalizer`` subclasses map dB-scale spectrograms to a fixed range.
* ``AudioAugmentor`` applies SpecAugment-style time/frequency masking.
* ``TrimAdjuster`` crops spectrograms to a fixed target shape.
* ``DataPipeline`` composes the above into a single ``forward`` call.
* ``AudioDataModule`` is the corresponding PyTorch Lightning DataModule.
"""

from __future__ import annotations

import math
from typing import Generator

import pytorch_lightning as pl
import torch
import torch.nn as nn
import torchaudio
import torchaudio.transforms as T
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from src.configs import (
    AudioAugmentorConfig,
    AudioPreprocessorConfig,
    MixingAudioDatasetConfig,
    NormalizerConfig,
)


# ---------------------------------------------------------------------------
# Abstract base classes
# ---------------------------------------------------------------------------


class Normalizer(nn.Module):
    """Base class for spectrogram normalisers."""

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class Scaler(nn.Module):
    """Base class for spectrogram scale converters."""

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class SpectrogramProcessor(nn.Module):
    """Base class for waveform-to-spectrogram processors."""

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class Adjuster(nn.Module):
    """Base class for spectrogram shape adjusters (crop / pad)."""

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Streaming audio loader
# ---------------------------------------------------------------------------


class AudioLoader(IterableDataset):
    """Streams matched noisy/clean audio windows from paired file lists.

    The dataset expects two aligned lists of file paths (one for the noisy
    signal and one for the clean reference). Files are split into equally
    sized windows and yielded as ``(noisy_window, clean_window)`` tensors.
    Padding is applied for signals shorter than the target window.
    """

    def __init__(
        self,
        clean_filepaths: list[str],
        noisy_filepaths: list[str],
        config: MixingAudioDatasetConfig,
        skip_ratio: int = 1,
    ) -> None:
        super().__init__()
        self.clean_paths = clean_filepaths
        self.noisy_paths = noisy_filepaths
        self.cfg = config
        self.skip_ratio = skip_ratio

        self.segment_samples = int(self.cfg.segment_sec * self.cfg.sample_rate)
        self.overlap_samples = int(self.cfg.overlap * self.cfg.sample_rate)
        self.base_step = self.segment_samples - self.overlap_samples

    def load_audio(self, path: str) -> torch.Tensor:
        """Load a mono waveform, validating that the sample rate matches."""
        waveform, sr = torchaudio.load(path)
        if sr != self.cfg.sample_rate:
            raise ValueError(
                f"Sample rate mismatch: expected {self.cfg.sample_rate}, got {sr} for {path}"
            )
        return waveform.squeeze(0)

    def align_probe(self, audio: torch.Tensor) -> torch.Tensor:
        """Split ``audio`` into fixed-size (optionally overlapping) windows.

        Pads with zeros when the audio is shorter than a single window and
        drops the remainder that does not fit an integer number of windows.
        """
        length = audio.shape[0]
        window = self.segment_samples
        step = self.base_step

        if length < window:
            pad_amount = window - length
            audio = torch.nn.functional.pad(audio, (0, pad_amount))
            return audio.unsqueeze(0)
        return audio.unfold(0, window, step)

    def __iter__(self) -> Generator[tuple[torch.Tensor, torch.Tensor], None, None]:
        worker_info = get_worker_info()
        clean_paths = self.clean_paths[:]
        noisy_paths = self.noisy_paths[:]

        if worker_info is not None:
            per_worker = int(math.ceil(len(clean_paths) / float(worker_info.num_workers)))
            worker_id = worker_info.id
            iter_start = worker_id * per_worker
            iter_end = min(iter_start + per_worker, len(clean_paths))
            clean_paths = clean_paths[iter_start:iter_end]
            noisy_paths = noisy_paths[iter_start:iter_end]

        for noisy_path, clean_path in zip(noisy_paths, clean_paths):
            noisy_audio = self.load_audio(noisy_path)
            clean_audio = self.load_audio(clean_path)

            noisy_windows = self.align_probe(noisy_audio)
            clean_windows = self.align_probe(clean_audio)
            num_windows = min(noisy_windows.shape[0], clean_windows.shape[0])

            for i in range(0, num_windows, self.skip_ratio):
                yield noisy_windows[i], clean_windows[i]


# ---------------------------------------------------------------------------
# Spectrogram processors
# ---------------------------------------------------------------------------


class AmplitudeSpectrogramProcessor(SpectrogramProcessor):
    """Compute amplitude STFT spectrograms from mono waveforms."""

    def __init__(self, config: AudioPreprocessorConfig) -> None:
        super().__init__()
        self.cfg = config
        self.spectrogram = T.Spectrogram(
            n_fft=self.cfg.n_fft,
            win_length=self.cfg.window_length,
            hop_length=self.cfg.hop_length,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.spectrogram(x)
        return x.unsqueeze(1)


class MelSpectrogramProcessor(SpectrogramProcessor):
    """Compute mel spectrograms from mono waveforms."""

    def __init__(self, config: AudioPreprocessorConfig) -> None:
        super().__init__()
        self.cfg = config
        self.mel_spectrogram = T.MelSpectrogram(
            sample_rate=self.cfg.sample_rate,
            n_fft=self.cfg.n_fft,
            win_length=self.cfg.window_length,
            hop_length=self.cfg.hop_length,
            n_mels=self.cfg.n_mels,
            f_min=0,
            f_max=self.cfg.sample_rate // 2,
            power=1.0 if self.cfg.spec_type == "amplitude" else 2.0,
            mel_scale=self.cfg.mel_scale,
            norm=self.cfg.mel_scale,
            center=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.mel_spectrogram(x)
        return x.unsqueeze(1)


# ---------------------------------------------------------------------------
# Scale converters
# ---------------------------------------------------------------------------


class AudioToDBScaler(Scaler):
    """Convert amplitude or power spectrograms to the decibel scale."""

    def __init__(self, audio_preprocessor_config: AudioPreprocessorConfig) -> None:
        super().__init__()
        self.top_db = audio_preprocessor_config.top_db
        self.stype = audio_preprocessor_config.spec_type
        self.amplitude_to_db = T.AmplitudeToDB(top_db=self.top_db, stype=self.stype)

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        return self.amplitude_to_db(spec)


class DBToLogScaler(Scaler):
    """Convert decibel spectrograms into the natural-log scale used by HiFi-GAN.

    HiFi-GAN was trained on ``log(clamp(linear_mel, min=1e-5))``. To feed
    predictions from a dB-scale generator into HiFi-GAN we first invert the
    ``AmplitudeToDB`` transform and then take the natural logarithm.
    """

    def __init__(self, audio_preprocessor_config: AudioPreprocessorConfig) -> None:
        super().__init__()
        self.cfg = audio_preprocessor_config
        self.factor = 20.0 if self.cfg.spec_type == "amplitude" else 10.0

    def db_to_linear(self, spec_db: torch.Tensor) -> torch.Tensor:
        """Invert ``AmplitudeToDB``, returning a linear-magnitude spectrogram."""
        return torch.pow(10.0, spec_db / self.factor)

    def linear_to_log(self, spec_linear: torch.Tensor) -> torch.Tensor:
        """Apply the clamped natural logarithm expected by HiFi-GAN."""
        return torch.log(torch.clamp(spec_linear, min=1e-5))

    def forward(self, spec_db: torch.Tensor) -> torch.Tensor:
        return self.linear_to_log(self.db_to_linear(spec_db))


class AmplitudeToLog1pScaler(Scaler):
    """Compress amplitude spectrograms via ``log1p`` (unused in MelReGAN)."""

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        return torch.log1p(spec)


# ---------------------------------------------------------------------------
# Normalisers
# ---------------------------------------------------------------------------


class StandardNormalizer(Normalizer):
    """Standard-score normaliser using precomputed mean and standard deviation."""

    def __init__(self, config: NormalizerConfig) -> None:
        super().__init__()
        self.mean = config.mean
        self.std = config.std

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        return (spec - self.mean) / (self.std + 1e-12)


class MinMaxFixedNormalizer(Normalizer):
    """Fixed-range dB normaliser that maps ``[min_db, max_db]`` to ``[-1, 1]`` or ``[0, 1]``.

    The inverse ``denormalize`` mapping is provided so downstream losses can
    reconstruct dB-scale spectrograms for computing linear-domain losses.
    """

    def __init__(self, config: NormalizerConfig) -> None:
        super().__init__()
        self.min_db = config.min_db
        self.max_db = config.max_db
        self.db_range = config.max_db - config.min_db
        self.scale_type = config.scale_type

    def forward(self, spec_db: torch.Tensor) -> torch.Tensor:
        spec_db = torch.clamp(spec_db, min=self.min_db, max=self.max_db)
        spec_norm = (spec_db - self.min_db) / (self.db_range + 1e-12)
        if self.scale_type == "0_1":
            return spec_norm
        return spec_norm * 2.0 - 1.0

    def denormalize(self, spec_norm: torch.Tensor) -> torch.Tensor:
        if self.scale_type == "0_1":
            spec_0_1 = spec_norm
        else:
            spec_0_1 = (spec_norm + 1.0) / 2.0
        return spec_0_1 * self.db_range + self.min_db


# ---------------------------------------------------------------------------
# Augmentor and adjuster
# ---------------------------------------------------------------------------


class AudioAugmentor(nn.Module):
    """SpecAugment-style time and frequency masking for training-time augmentation."""

    def __init__(
        self,
        augmentor_config: AudioAugmentorConfig,
        audio_preprocessor_config: AudioPreprocessorConfig,
    ) -> None:
        super().__init__()
        self.aug_cfg = augmentor_config
        self.audio_cfg = audio_preprocessor_config
        self.time_mask_param = int(
            self.aug_cfg.time_mask_secs * self.audio_cfg.sample_rate / self.audio_cfg.hop_length
        )
        self.freq_mask_param = self.aug_cfg.freq_mask_bins
        self.time_mask = (
            T.TimeMasking(time_mask_param=self.time_mask_param)
            if self.time_mask_param != 0
            else None
        )
        self.freq_mask = (
            T.FrequencyMasking(freq_mask_param=self.freq_mask_param)
            if self.freq_mask_param is not None
            else None
        )

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        if self.time_mask:
            spec = self.time_mask(spec)
        if self.freq_mask:
            spec = self.freq_mask(spec)
        return spec


class TrimAdjuster(Adjuster):
    """Crop spectrograms to a fixed ``(mel, frame)`` target shape."""

    def __init__(self, audio_preprocessor_config: AudioPreprocessorConfig) -> None:
        super().__init__()
        self.target_shape = audio_preprocessor_config.max_spec_shapes

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        return spec[:, :, : self.target_shape[0], : self.target_shape[1]]


# ---------------------------------------------------------------------------
# Pipeline and Lightning DataModule
# ---------------------------------------------------------------------------


class DataPipeline(nn.Module):
    """Composable audio preprocessing pipeline.

    The pipeline runs, in order: spectrogram computation, augmentation
    (only on the noisy branch), scale conversion (e.g. amplitude -> dB),
    normalisation and shape adjustment. Every stage is optional, allowing
    the same class to be reused at inference time with a subset of steps.
    """

    def __init__(
        self,
        preprocessor: SpectrogramProcessor | None = None,
        augmentor: AudioAugmentor | None = None,
        scale_converter: Scaler | None = None,
        scaler: Normalizer | None = None,
        adjuster: Adjuster | None = None,
    ) -> None:
        super().__init__()
        self.preprocessor = preprocessor
        self.augmentor = augmentor
        self.scale_converter = scale_converter
        self.scaler = scaler
        self.adjuster = adjuster

    def forward_single(self, x: torch.Tensor, augment: bool = False) -> torch.Tensor:
        """Run the pipeline on a single unpaired batch.

        Used at inference time, where there is no clean reference. The
        augmentor is skipped by default so the transform stays deterministic.
        """
        if self.preprocessor:
            x = self.preprocessor(x)
        if self.augmentor and augment:
            x = self.augmentor(x)
        if self.scale_converter:
            x = self.scale_converter(x)
        if self.scaler:
            x = self.scaler(x)
        if self.adjuster:
            x = self.adjuster(x)
        return x

    def forward(
        self, x: torch.Tensor, y: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the pipeline on a paired ``(noisy, clean)`` batch."""
        if self.preprocessor:
            x = self.preprocessor(x)
            y = self.preprocessor(y)
        if self.augmentor:
            x = self.augmentor(x)
        if self.scale_converter:
            x = self.scale_converter(x)
            y = self.scale_converter(y)
        if self.scaler:
            x = self.scaler(x)
            y = self.scaler(y)
        if self.adjuster:
            x = self.adjuster(x)
            y = self.adjuster(y)
        return x, y


class AudioDataModule(pl.LightningDataModule):
    """PyTorch Lightning DataModule wrapping two ``AudioLoader`` instances."""

    def __init__(
        self,
        train_ds: AudioLoader,
        val_ds: AudioLoader,
        batch_size: int = 32,
        num_workers: int = 4,
    ) -> None:
        super().__init__()
        self.train_ds = train_ds
        self.val_ds = val_ds
        self.batch_size = batch_size
        self.num_workers = num_workers

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_ds,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
            prefetch_factor=16 if self.num_workers > 0 else None,
            drop_last=True,
            shuffle=False,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_ds,
            batch_size=self.batch_size,
            num_workers=max(4, self.num_workers),
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
            prefetch_factor=16 if self.num_workers > 0 else None,
            drop_last=False,
            shuffle=False,
        )
