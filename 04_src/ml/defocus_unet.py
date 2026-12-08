"""Compact one-input, one-output U-Net for black-module prediction."""

import torch
from torch import nn
import torch.nn.functional as F


def double_conv(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),
    )


class DefocusUNet(nn.Module):
    """Predict black-foreground logits with shape [batch,1,height,width].

    Inputs are grayscale intensities: black=0, white=1. Outputs are unbounded
    logits, not grayscale pixels. Use BCEWithLogitsLoss during training and
    sigmoid(logits) to obtain black probabilities during inference.
    """

    def __init__(self, base_channels=16):
        super().__init__()
        if base_channels <= 0:
            raise ValueError("base_channels must be positive")
        self.encoder1 = double_conv(1, base_channels)
        self.encoder2 = double_conv(base_channels, base_channels * 2)
        self.bottleneck = double_conv(base_channels * 2, base_channels * 4)
        self.pool = nn.MaxPool2d(2)
        self.decoder2 = double_conv(base_channels * 6, base_channels * 2)
        self.decoder1 = double_conv(base_channels * 3, base_channels)
        self.output = nn.Conv2d(base_channels, 1, kernel_size=1)

    def forward(self, image):
        if image.ndim != 4 or image.shape[1] != 1:
            raise ValueError("Expected a [batch,1,height,width] grayscale tensor")
        if min(image.shape[-2:]) < 4:
            raise ValueError("Images must be at least 4x4 for two pooling levels")

        skip1 = self.encoder1(image)
        skip2 = self.encoder2(self.pool(skip1))
        features = self.bottleneck(self.pool(skip2))

        up2 = F.interpolate(features, size=skip2.shape[-2:], mode="bilinear", align_corners=False)
        decoded2 = self.decoder2(torch.cat([up2, skip2], dim=1))
        up1 = F.interpolate(decoded2, size=skip1.shape[-2:], mode="bilinear", align_corners=False)
        decoded1 = self.decoder1(torch.cat([up1, skip1], dim=1))
        return self.output(decoded1)
