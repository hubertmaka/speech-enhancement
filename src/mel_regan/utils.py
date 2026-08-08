# Author: Hubert Mąka
# Copyright (c) 2026 Hubert Mąka
#
# SPDX-License-Identifier: MIT
# Licensed under the MIT License. See the LICENSE file in the project root
# for the full license text.

"""Factory helpers used to assemble the full MelReGAN training run.

The module concentrates the boilerplate needed to turn dataclass
configurations into concrete PyTorch Lightning objects: datasets, the
preprocessing pipeline, the DataModule, the strategy, callbacks, loggers,
and the ``Trainer``. Higher-level code (``train.py``, notebooks) can then
compose the run with a single call.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytorch_lightning as pl
from pytorch_lightning.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ModelSummary,
    TQDMProgressBar,
)
from pytorch_lightning.loggers import CSVLogger, TensorBoardLogger

from src.callbacks import SpectrogramLogger
from src.configs import (
    AudioAugmentorConfig,
    AudioPreprocessorConfig,
    MelReGANTrainConfig,
    MixingAudioDatasetConfig,
    NormalizerConfig,
)
from src.datasets import (
    AudioAugmentor,
    AudioDataModule,
    AudioLoader,
    AudioToDBScaler,
    DataPipeline,
    MelSpectrogramProcessor,
    MinMaxFixedNormalizer,
    Normalizer,
    TrimAdjuster,
)
from src.mel_regan.models import MelReGANDiscriminator, MelReGANGenerator
from src.mel_regan.strategies import MelReGAN


def create_configs() -> dict[str, dataclass]:
    """Return the reference dataclass configuration used by the paper."""
    return {
        "mixing_audio_cfg": MixingAudioDatasetConfig(
            sample_rate=16000,
            segment_sec=2.096,
            overlap=0.0,
            min_snr=-2.5,
            max_snr=17.5,
            skip_ratio=1,
        ),
        "audio_preprocessor_cfg": AudioPreprocessorConfig(
            sample_rate=16000,
            n_fft=1024,
            window_length=1024,
            hop_length=256,
            n_mels=80,
            top_db=80,
            mask_loss_threshold=-1.0,
            mask_loss_weight=1.0,
            spec_type="amplitude",
            mel_scale="slaney",
            max_spec_shapes=(80, 128),
        ),
        "normalizer_cfg": NormalizerConfig(
            min_db=-80.0,
            max_db=0.0,
            scale_type="-1_1",
            std=1.0,
            mean=0.0,
        ),
        "audio_augmentor_cfg": AudioAugmentorConfig(
            time_mask_secs=0.1,
            freq_mask_bins=None,
        ),
        "train_cfg": MelReGANTrainConfig(
            batch_size=64,
            num_workers=4,
            max_epochs=200,
            learning_rate=0.0002,
            lambda_mag=100.0,
            lambda_sc=100.0,
            discriminator_train_freq=2,
            label_smoothing=0.9,
            warmup_epochs=5,
            g_filters=128,
            d_filters=32,
            g_input_channels=1,
            d_input_channels=2,
        ),
    }


def create_dataset(
    noisy_filepaths: list[str],
    clean_filepaths: list[str],
    mixing_audio_cfg: MixingAudioDatasetConfig,
    *,
    skip_ratio: int = 1,
) -> AudioLoader:
    """Build a streaming ``AudioLoader`` for either training or validation."""
    return AudioLoader(
        clean_filepaths=clean_filepaths,
        noisy_filepaths=noisy_filepaths,
        config=mixing_audio_cfg,
        skip_ratio=skip_ratio,
    )


def create_scaler(cfg: NormalizerConfig) -> MinMaxFixedNormalizer:
    """Return the fixed-range dB normaliser used by the model."""
    return MinMaxFixedNormalizer(cfg)


def create_pipeline(
    audio_preprocessor_cfg: AudioPreprocessorConfig,
    audio_augmentor_cfg: AudioAugmentorConfig,
    normalizer_cfg: NormalizerConfig,
) -> DataPipeline:
    """Assemble the full preprocessing pipeline: mel -> dB -> normalise -> trim."""
    preprocessor = MelSpectrogramProcessor(config=audio_preprocessor_cfg)
    scale_converter = AudioToDBScaler(audio_preprocessor_cfg)
    augmentor = AudioAugmentor(
        audio_preprocessor_config=audio_preprocessor_cfg,
        augmentor_config=audio_augmentor_cfg,
    )
    adjuster = TrimAdjuster(audio_preprocessor_cfg)
    scaler = create_scaler(normalizer_cfg)

    return DataPipeline(
        preprocessor=preprocessor,
        augmentor=augmentor,
        scaler=scaler,
        adjuster=adjuster,
        scale_converter=scale_converter,
    )


def create_data_module(
    train_dataset: AudioLoader,
    val_dataset: AudioLoader,
    batch_size: int,
    num_workers: int,
) -> AudioDataModule:
    """Wrap the training/validation datasets into a Lightning DataModule."""
    return AudioDataModule(
        train_ds=train_dataset,
        val_ds=val_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
    )


def create_strategy(
    generator: MelReGANGenerator,
    discriminator: MelReGANDiscriminator,
    pipeline: DataPipeline,
    scaler: Normalizer,
    audio_cfg: AudioPreprocessorConfig,
    cfg: MelReGANTrainConfig,
) -> MelReGAN:
    """Instantiate the Lightning strategy used to train MelReGAN."""
    return MelReGAN(
        generator=generator,
        discriminator=discriminator,
        pipeline=pipeline,
        scaler=scaler,
        audio_cfg=audio_cfg,
        lr=cfg.learning_rate,
        lambda_mag=cfg.lambda_mag,
        lambda_sc=cfg.lambda_sc,
        discriminator_train_freq=cfg.discriminator_train_freq,
        label_smoothing=cfg.label_smoothing,
        warmup_epochs=cfg.warmup_epochs,
    )


def create_callbacks(checkpoints_dir: str = "checkpoints") -> list:
    """Return the standard set of training callbacks."""
    checkpoint_callback = ModelCheckpoint(
        dirpath=checkpoints_dir,
        filename="MelReGAN-{epoch:02d}-{val_loss:.4f}",
        save_top_k=3,
        monitor="val_loss",
        verbose=True,
        save_last=True,
        mode="min",
    )
    early_stopping_callback = EarlyStopping(
        monitor="val_loss",
        patience=50,
        verbose=True,
        mode="min",
    )
    return [
        checkpoint_callback,
        early_stopping_callback,
        SpectrogramLogger(),
        TQDMProgressBar(),
        ModelSummary(max_depth=2),
    ]


def create_loggers(
    tb_dir: str = "tb_logs",
    csv_dir: str = "csv_logs",
    name: str = "mel_MelReGAN",
) -> tuple[TensorBoardLogger, CSVLogger]:
    """Return TensorBoard and CSV loggers writing under the given directories."""
    return TensorBoardLogger(save_dir=tb_dir, name=name), CSVLogger(
        save_dir=csv_dir, name=name
    )


def create_trainer(
    max_epochs: int,
    loggers: list,
    callbacks: list,
    precision: str = "16-mixed",
    log_every_n_steps: int = 50,
) -> pl.Trainer:
    """Return a ``pl.Trainer`` configured for mixed-precision GPU training."""
    return pl.Trainer(
        max_epochs=max_epochs,
        callbacks=callbacks,
        logger=loggers,
        accelerator="auto",
        devices="auto",
        benchmark=True,
        precision=precision,
        deterministic=False,
        log_every_n_steps=log_every_n_steps,
    )
