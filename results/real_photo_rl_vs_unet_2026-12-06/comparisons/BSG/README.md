# Blur + shadow + glare — all 3 included comparisons

[Back to overall results](../../README.md) · [Source photograph](../../source_photos/DSG_IMG_3362.jpeg)

**After shared grid readout:** RL40 0/3 (0.0%); U-Net 0/3 (0.0%).
**Mean module error:** RL40 26.53%; U-Net 25.09%.

The full set is shown below, including failures. Columns: camera RGB, shared normalized input, RL40 direct binary, U-Net direct binary, RL40 grid, U-Net grid, digital reference.

| QR identity | RL40 direct → grid | U-Net direct → grid | RL40 MER | U-Net MER | Group |
| --- | --- | --- | ---: | ---: | --- |
| [qr_0004](#qr-0004) | failed → failed | failed → failed | 33.33% | 36.28% | audit |
| [qr_0008](#qr-0008) | failed → failed | failed → failed | 16.10% | 12.93% | audit |
| [qr_0012](#qr-0012) | failed → failed | failed → failed | 30.16% | 26.08% | development |

## qr-0004

Bright specular patch obscures the upper-left body; a dark shadow band crosses the middle/lower body. Blur remains visible. **Approximate registration: interpret module error cautiously.**

![Blur + shadow + glare qr_0004: original input, direct restoration, grid readout and reference](qr_0004.jpg)

[Camera crop](../../crops/BSG/qr_0004/input_rgb.png) · [Normalized input](../../crops/BSG/qr_0004/normalized_gray.png) · [RL40 grayscale](../../crops/BSG/qr_0004/rl40_gray.png) · [U-Net soft display](../../crops/BSG/qr_0004/unet_soft.png) · [All lossless outputs](../../crops/BSG/qr_0004/)

## qr-0008

Specular streak crosses the lower-left finder/data; a dark shadow band enters the lower-right body corner. Blur remains visible.

![Blur + shadow + glare qr_0008: original input, direct restoration, grid readout and reference](qr_0008.jpg)

[Camera crop](../../crops/BSG/qr_0008/input_rgb.png) · [Normalized input](../../crops/BSG/qr_0008/normalized_gray.png) · [RL40 grayscale](../../crops/BSG/qr_0008/rl40_gray.png) · [U-Net soft display](../../crops/BSG/qr_0008/unet_soft.png) · [All lossless outputs](../../crops/BSG/qr_0008/)

## qr-0012

Dark shadow covers the left body/finders; a strong specular streak covers the center/right data. Blur remains visible. **Approximate registration: interpret module error cautiously.**

![Blur + shadow + glare qr_0012: original input, direct restoration, grid readout and reference](qr_0012.jpg)

[Camera crop](../../crops/BSG/qr_0012/input_rgb.png) · [Normalized input](../../crops/BSG/qr_0012/normalized_gray.png) · [RL40 grayscale](../../crops/BSG/qr_0012/rl40_gray.png) · [U-Net soft display](../../crops/BSG/qr_0012/unet_soft.png) · [All lossless outputs](../../crops/BSG/qr_0012/)
