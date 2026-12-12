"""Shared U-Net with separate black-module and finder-module logits."""

import torch
from torch import nn
from torch.nn import functional as F

from experiments.defocus.defocus_unet import double_conv


class GlareUNet(nn.Module):
    def __init__(self, base_channels=16):
        super().__init__()
        c = base_channels
        self.pool = nn.MaxPool2d(2)
        self.encoder1 = double_conv(1, c)
        self.encoder2 = double_conv(c, 2 * c)
        self.encoder3 = double_conv(2 * c, 4 * c)
        self.bottleneck = double_conv(4 * c, 8 * c)
        self.decoder3 = double_conv(12 * c, 4 * c)
        self.decoder2 = double_conv(6 * c, 2 * c)
        self.decoder1 = double_conv(3 * c, c)
        self.qr_head = nn.Conv2d(c, 1, kernel_size=1)
        self.finder_head = nn.Conv2d(c, 1, kernel_size=1)

    @staticmethod
    def with_skip(features, skip):
        up = F.interpolate(features, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat((up, skip), dim=1)

    def forward(self, image):
        skip1 = self.encoder1(image)
        skip2 = self.encoder2(self.pool(skip1))
        skip3 = self.encoder3(self.pool(skip2))
        features = self.bottleneck(self.pool(skip3))
        features = self.decoder3(self.with_skip(features, skip3))
        features = self.decoder2(self.with_skip(features, skip2))
        features = self.decoder1(self.with_skip(features, skip1))
        return self.qr_head(features), self.finder_head(features)


def focal_tversky(logits, target, alpha, beta, gamma):
    """Mean per-image loss with alpha on false positives and beta on false negatives."""
    predicted = logits.float().sigmoid().flatten(1)
    target = target.float().flatten(1)
    tp = (predicted * target).sum(dim=1)
    fp = (predicted * (1 - target)).sum(dim=1)
    fn = ((1 - predicted) * target).sum(dim=1)
    score = (tp + 1e-6) / (tp + alpha * fp + beta * fn + 1e-6)
    return (1 - score).clamp_min(1e-6).pow(gamma).mean()


def combined_black_probability(qr_logits, finder_logits, finder_boost):
    """Allow confident black finder pixels to reinforce the QR prediction."""
    qr_black = qr_logits.float().sigmoid()
    finder_black = finder_logits.float().sigmoid()
    return torch.maximum(qr_black, finder_boost * finder_black)
