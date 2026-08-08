# Author: Hubert Mąka
# Copyright (c) 2026 Hubert Mąka
#
# SPDX-License-Identifier: MIT
# Licensed under the MIT License. See the LICENSE file in the project root
# for the full license text.

"""Shared low-level utilities used by multiple sub-packages."""

import torch.nn as nn


def init_weights(m: nn.Module) -> None:
    """Initialise convolutional and normalisation layers in-place.

    Convolutions receive N(0, 0.02) weights and zero biases; normalisation
    layers receive N(1, 0.02) scales and zero biases. Matches the DCGAN /
    Pix2Pix initialisation convention.
    """
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(m.weight.data, 0.0, 0.02)
        if m.bias is not None:
            nn.init.constant_(m.bias.data, 0.0)
    elif isinstance(m, (nn.BatchNorm2d, nn.InstanceNorm2d)):
        if m.weight is not None:
            nn.init.normal_(m.weight.data, 1.0, 0.02)
        if m.bias is not None:
            nn.init.constant_(m.bias.data, 0.0)
