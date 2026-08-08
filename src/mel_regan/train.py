# Author: Hubert Mąka
# Copyright (c) 2026 Hubert Mąka
#
# SPDX-License-Identifier: MIT
# Licensed under the MIT License. See the LICENSE file in the project root
# for the full license text.

"""CLI-friendly training entry point for MelReGAN.

Run as a module (``python -m src.mel_regan.train --help``) or via the
``train/train_melregan.py`` wrapper script.
"""

from __future__ import annotations

import argparse
import os

import pytorch_lightning as pl

from src.datasets import AudioDataModule
from src.mel_regan.files_utils import create_filepaths
from src.mel_regan.strategies import MelReGAN
from src.mel_regan.models import MelReGANDiscriminator, MelReGANGenerator
from src.mel_regan.utils import (
    create_callbacks,
    create_configs,
    create_data_module,
    create_dataset,
    create_loggers,
    create_pipeline,
    create_scaler,
    create_strategy,
    create_trainer,
)
from src.utils import init_weights


def build_run(
    train_root: str,
    valid_root: str,
) -> tuple[pl.Trainer, MelReGAN, AudioDataModule]:
    """Assemble the trainer, model, and DataModule for a training run.

    ``train_root`` / ``valid_root`` must point at directories that contain
    ``noisy/`` and ``clean/`` speaker sub-directories.
    """
    configs = create_configs()

    train_filepaths = create_filepaths(train_root)
    val_filepaths = create_filepaths(valid_root)

    train_dataset = create_dataset(
        clean_filepaths=train_filepaths["clean"],
        noisy_filepaths=train_filepaths["noisy"],
        mixing_audio_cfg=configs["mixing_audio_cfg"],
        skip_ratio=configs["mixing_audio_cfg"].skip_ratio,
    )
    val_dataset = create_dataset(
        clean_filepaths=val_filepaths["clean"],
        noisy_filepaths=val_filepaths["noisy"],
        mixing_audio_cfg=configs["mixing_audio_cfg"],
        skip_ratio=configs["mixing_audio_cfg"].skip_ratio,
    )

    pipeline = create_pipeline(
        audio_preprocessor_cfg=configs["audio_preprocessor_cfg"],
        audio_augmentor_cfg=configs["audio_augmentor_cfg"],
        normalizer_cfg=configs["normalizer_cfg"],
    )
    data_module = create_data_module(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        batch_size=configs["train_cfg"].batch_size,
        num_workers=configs["train_cfg"].num_workers,
    )

    generator = MelReGANGenerator(start_filters=configs["train_cfg"].g_filters)
    discriminator = MelReGANDiscriminator(
        in_channels=configs["train_cfg"].d_input_channels,
        start_filters=configs["train_cfg"].d_filters,
    )
    generator.apply(init_weights)
    discriminator.apply(init_weights)

    model = create_strategy(
        generator=generator,
        discriminator=discriminator,
        pipeline=pipeline,
        scaler=create_scaler(configs["normalizer_cfg"]),
        audio_cfg=configs["audio_preprocessor_cfg"],
        cfg=configs["train_cfg"],
    )
    callbacks = create_callbacks()
    loggers = create_loggers()
    trainer = create_trainer(
        max_epochs=configs["train_cfg"].max_epochs,
        loggers=loggers,
        callbacks=callbacks,
    )
    return trainer, model, data_module


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the MelReGAN speech-enhancement model.")
    parser.add_argument(
        "--train-root",
        required=True,
        help="Path to the training subset (contains 'noisy/' and 'clean/').",
    )
    parser.add_argument(
        "--valid-root",
        required=True,
        help="Path to the validation subset (contains 'noisy/' and 'clean/').",
    )
    parser.add_argument(
        "--resume-from",
        default="checkpoints/last.ckpt",
        help="Optional checkpoint to resume from. Ignored when the file does not exist.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    trainer, model, data_module = build_run(args.train_root, args.valid_root)

    if args.resume_from and os.path.exists(args.resume_from):
        print(f"Resuming training from checkpoint: {args.resume_from}")
        trainer.fit(model, datamodule=data_module, ckpt_path=args.resume_from)
    else:
        print("Starting training from scratch.")
        trainer.fit(model, datamodule=data_module)


if __name__ == "__main__":
    main()
