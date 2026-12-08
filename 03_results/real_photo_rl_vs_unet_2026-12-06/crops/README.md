# Individual crops and restoration outputs

All 51 evaluated cases appear under `<condition>/<qr_id>/`. No excluded or partially captured QR body is added to the evaluation.

- `input_rgb.png`, `raw_gray.png`: aligned camera input.
- `normalized_gray.png`: common local-range-normalized input.
- `normalized_binary.png`, `normalized_grid.png`: no-restoration controls.
- `rl20_gray.png`, `rl40_gray.png`: continuous RL restorations.
- `rl20_binary.png`, `rl40_binary.png`: direct thresholded restorations.
- `rl20_grid.png`, `rl40_grid.png`: common module-grid rendering.
- `unet_soft.png`: continuous white-probability display, not camera radiometry.
- `unet_binary.png`, `unet_grid.png`: direct neural binary prediction and shared grid rendering.
- `target.png`: digital reference, used only for scoring and display.
- `valid_mask.png`: source-frame support; white indicates observed pixels.

Grid readout votes from predicted pixels only; it does not fill cells from reference values or finder templates. See [comparison panels](../README.md#browse-every-comparison).
