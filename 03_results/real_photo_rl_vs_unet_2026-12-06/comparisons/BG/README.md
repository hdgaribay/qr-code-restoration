# Blur + glare — all 11 included comparisons

[Back to overall results](../../README.md) · [Source photograph](../../source_photos/DG_IMG_3359.jpeg)

**After shared grid readout:** RL40 1/11 (9.1%); U-Net 1/11 (9.1%).
**Mean module error:** RL40 6.20%; U-Net 7.36%.

The full set is shown below, including failures. Columns: camera RGB, shared normalized input, RL40 direct binary, U-Net direct binary, RL40 grid, U-Net grid, digital reference.

| QR identity | RL40 direct → grid | U-Net direct → grid | RL40 MER | U-Net MER | Group |
| --- | --- | --- | ---: | ---: | --- |
| [qr_0001](#qr-0001) | failed → failed | failed → failed | 7.71% | 8.84% | audit |
| [qr_0005](#qr-0005) | failed → failed | failed → failed | 1.13% | 2.27% | audit |
| [qr_0006](#qr-0006) | failed → failed | failed → failed | 5.22% | 7.94% | audit |
| [qr_0007](#qr-0007) | failed → failed | failed → failed | 2.95% | 2.95% | audit |
| [qr_0008](#qr-0008) | failed → failed | failed → failed | 6.35% | 8.84% | audit |
| [qr_0011](#qr-0011) | failed → failed | failed → failed | 11.79% | 12.70% | audit |
| [qr_0014](#qr-0014) | failed → failed | failed → failed | 2.04% | 3.63% | development |
| [qr_0015](#qr-0015) | failed → failed | failed → failed | 19.73% | 23.36% | audit |
| [qr_0018](#qr-0018) | failed → failed | failed → failed | 8.16% | 6.80% | audit |
| [qr_0019](#qr-0019) | failed → decoded | failed → failed | 0.45% | 1.81% | audit |
| [qr_0020](#qr-0020) | failed → failed | failed → decoded | 2.72% | 1.81% | development |

## qr-0001

Broad diagonal specular highlight crosses the lower-left finder and data.

![Blur + glare qr_0001: original input, direct restoration, grid readout and reference](qr_0001.jpg)

[Camera crop](../../crops/BG/qr_0001/input_rgb.png) · [Normalized input](../../crops/BG/qr_0001/normalized_gray.png) · [RL40 grayscale](../../crops/BG/qr_0001/rl40_gray.png) · [U-Net soft display](../../crops/BG/qr_0001/unet_soft.png) · [All lossless outputs](../../crops/BG/qr_0001/)

## qr-0005

Specular washout crosses the upper-left finder and upper-left data.

![Blur + glare qr_0005: original input, direct restoration, grid readout and reference](qr_0005.jpg)

[Camera crop](../../crops/BG/qr_0005/input_rgb.png) · [Normalized input](../../crops/BG/qr_0005/normalized_gray.png) · [RL40 grayscale](../../crops/BG/qr_0005/rl40_gray.png) · [U-Net soft display](../../crops/BG/qr_0005/unet_soft.png) · [All lossless outputs](../../crops/BG/qr_0005/)

## qr-0006

Diagonal specular washout crosses the central/right data and upper-right finder.

![Blur + glare qr_0006: original input, direct restoration, grid readout and reference](qr_0006.jpg)

[Camera crop](../../crops/BG/qr_0006/input_rgb.png) · [Normalized input](../../crops/BG/qr_0006/normalized_gray.png) · [RL40 grayscale](../../crops/BG/qr_0006/rl40_gray.png) · [U-Net soft display](../../crops/BG/qr_0006/unet_soft.png) · [All lossless outputs](../../crops/BG/qr_0006/)

## qr-0007

Specular washout obscures the upper-left finder and adjacent data.

![Blur + glare qr_0007: original input, direct restoration, grid readout and reference](qr_0007.jpg)

[Camera crop](../../crops/BG/qr_0007/input_rgb.png) · [Normalized input](../../crops/BG/qr_0007/normalized_gray.png) · [RL40 grayscale](../../crops/BG/qr_0007/rl40_gray.png) · [U-Net soft display](../../crops/BG/qr_0007/unet_soft.png) · [All lossless outputs](../../crops/BG/qr_0007/)

## qr-0008

Specular highlight overlaps lower-right data, with a smaller glint near the upper-right finder.

![Blur + glare qr_0008: original input, direct restoration, grid readout and reference](qr_0008.jpg)

[Camera crop](../../crops/BG/qr_0008/input_rgb.png) · [Normalized input](../../crops/BG/qr_0008/normalized_gray.png) · [RL40 grayscale](../../crops/BG/qr_0008/rl40_gray.png) · [U-Net soft display](../../crops/BG/qr_0008/unet_soft.png) · [All lossless outputs](../../crops/BG/qr_0008/)

## qr-0011

Broad specular washout overlaps all three finders and central data. **Approximate registration: interpret module error cautiously.**

![Blur + glare qr_0011: original input, direct restoration, grid readout and reference](qr_0011.jpg)

[Camera crop](../../crops/BG/qr_0011/input_rgb.png) · [Normalized input](../../crops/BG/qr_0011/normalized_gray.png) · [RL40 grayscale](../../crops/BG/qr_0011/rl40_gray.png) · [U-Net soft display](../../crops/BG/qr_0011/unet_soft.png) · [All lossless outputs](../../crops/BG/qr_0011/)

## qr-0014

Vertical specular washout overlaps the upper-right finder and right data.

![Blur + glare qr_0014: original input, direct restoration, grid readout and reference](qr_0014.jpg)

[Camera crop](../../crops/BG/qr_0014/input_rgb.png) · [Normalized input](../../crops/BG/qr_0014/normalized_gray.png) · [RL40 grayscale](../../crops/BG/qr_0014/rl40_gray.png) · [U-Net soft display](../../crops/BG/qr_0014/unet_soft.png) · [All lossless outputs](../../crops/BG/qr_0014/)

## qr-0015

Broad specular washout covers much of the code body. **Approximate registration: interpret module error cautiously.**

![Blur + glare qr_0015: original input, direct restoration, grid readout and reference](qr_0015.jpg)

[Camera crop](../../crops/BG/qr_0015/input_rgb.png) · [Normalized input](../../crops/BG/qr_0015/normalized_gray.png) · [RL40 grayscale](../../crops/BG/qr_0015/rl40_gray.png) · [U-Net soft display](../../crops/BG/qr_0015/unet_soft.png) · [All lossless outputs](../../crops/BG/qr_0015/)

## qr-0018

Vertical specular streak crosses central/right data.

![Blur + glare qr_0018: original input, direct restoration, grid readout and reference](qr_0018.jpg)

[Camera crop](../../crops/BG/qr_0018/input_rgb.png) · [Normalized input](../../crops/BG/qr_0018/normalized_gray.png) · [RL40 grayscale](../../crops/BG/qr_0018/rl40_gray.png) · [U-Net soft display](../../crops/BG/qr_0018/unet_soft.png) · [All lossless outputs](../../crops/BG/qr_0018/)

## qr-0019

Specular streak/washout crosses central data and the lower-left finder region.

![Blur + glare qr_0019: original input, direct restoration, grid readout and reference](qr_0019.jpg)

[Camera crop](../../crops/BG/qr_0019/input_rgb.png) · [Normalized input](../../crops/BG/qr_0019/normalized_gray.png) · [RL40 grayscale](../../crops/BG/qr_0019/rl40_gray.png) · [U-Net soft display](../../crops/BG/qr_0019/unet_soft.png) · [All lossless outputs](../../crops/BG/qr_0019/)

## qr-0020

Vertical specular streak crosses the center of the QR body.

![Blur + glare qr_0020: original input, direct restoration, grid readout and reference](qr_0020.jpg)

[Camera crop](../../crops/BG/qr_0020/input_rgb.png) · [Normalized input](../../crops/BG/qr_0020/normalized_gray.png) · [RL40 grayscale](../../crops/BG/qr_0020/rl40_gray.png) · [U-Net soft display](../../crops/BG/qr_0020/unet_soft.png) · [All lossless outputs](../../crops/BG/qr_0020/)
