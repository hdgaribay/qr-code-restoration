# Severe blur — all 4 included comparisons

[Back to overall results](../../README.md) · [Source photograph](../../source_photos/D_severe_partial_IMG_3345.jpeg)

**After shared grid readout:** RL40 0/4 (0.0%); U-Net 3/4 (75.0%).
**Mean module error:** RL40 5.84%; U-Net 0.74%.

The full set is shown below, including failures. Columns: camera RGB, shared normalized input, RL40 direct binary, U-Net direct binary, RL40 grid, U-Net grid, digital reference.

| QR identity | RL40 direct → grid | U-Net direct → grid | RL40 MER | U-Net MER | Group |
| --- | --- | --- | ---: | ---: | --- |
| [qr_0010](#qr-0010) | failed → failed | failed → decoded | 5.22% | 0.45% | audit |
| [qr_0011](#qr-0011) | failed → failed | decoded → decoded | 7.26% | 0.68% | audit |
| [qr_0014](#qr-0014) | failed → failed | failed → decoded | 4.99% | 0.91% | development |
| [qr_0015](#qr-0015) | failed → failed | decoded → failed | 5.90% | 0.91% | audit |

## qr-0010

Defocus visible across the complete QR body; retain as severe-blur stress sample.

![Severe blur qr_0010: original input, direct restoration, grid readout and reference](qr_0010.jpg)

[Camera crop](../../crops/B_severe/qr_0010/input_rgb.png) · [Normalized input](../../crops/B_severe/qr_0010/normalized_gray.png) · [RL40 grayscale](../../crops/B_severe/qr_0010/rl40_gray.png) · [U-Net soft display](../../crops/B_severe/qr_0010/unet_soft.png) · [All lossless outputs](../../crops/B_severe/qr_0010/)

## qr-0011

Defocus visible across the complete QR body; retain as severe-blur stress sample.

![Severe blur qr_0011: original input, direct restoration, grid readout and reference](qr_0011.jpg)

[Camera crop](../../crops/B_severe/qr_0011/input_rgb.png) · [Normalized input](../../crops/B_severe/qr_0011/normalized_gray.png) · [RL40 grayscale](../../crops/B_severe/qr_0011/rl40_gray.png) · [U-Net soft display](../../crops/B_severe/qr_0011/unet_soft.png) · [All lossless outputs](../../crops/B_severe/qr_0011/)

## qr-0014

Defocus visible across the complete QR body; retain as severe-blur stress sample.

![Severe blur qr_0014: original input, direct restoration, grid readout and reference](qr_0014.jpg)

[Camera crop](../../crops/B_severe/qr_0014/input_rgb.png) · [Normalized input](../../crops/B_severe/qr_0014/normalized_gray.png) · [RL40 grayscale](../../crops/B_severe/qr_0014/rl40_gray.png) · [U-Net soft display](../../crops/B_severe/qr_0014/unet_soft.png) · [All lossless outputs](../../crops/B_severe/qr_0014/)

## qr-0015

Defocus visible across the complete QR body; retain as severe-blur stress sample.

![Severe blur qr_0015: original input, direct restoration, grid readout and reference](qr_0015.jpg)

[Camera crop](../../crops/B_severe/qr_0015/input_rgb.png) · [Normalized input](../../crops/B_severe/qr_0015/normalized_gray.png) · [RL40 grayscale](../../crops/B_severe/qr_0015/rl40_gray.png) · [U-Net soft display](../../crops/B_severe/qr_0015/unet_soft.png) · [All lossless outputs](../../crops/B_severe/qr_0015/)
