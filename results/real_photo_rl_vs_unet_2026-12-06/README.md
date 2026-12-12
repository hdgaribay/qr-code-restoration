# Matched team-photo results

This comparison used 51 registered crops. The camera-aware U-Net used the archived 600-step fine-tuning run. RL40 and U-Net used the same normalized input, fixed threshold, and majority-vote readout over the known 21×21 grid.

| Condition | Crops | Raw gray | RL40 + grid | Camera U-Net + grid |
| --- | ---: | ---: | ---: | ---: |
| [Blur](../../datasets/team_photos/crops/B) | 20 | 5/20 | 20/20 | 20/20 |
| [Severe blur](../../datasets/team_photos/crops/B_severe) | 4 | 0/4 | 0/4 | 3/4 |
| [Blur + shadow](../../datasets/team_photos/crops/BS) | 13 | 0/13 | 1/13 | 6/13 |
| [Blur + glare](../../datasets/team_photos/crops/BG) | 11 | 0/11 | 1/11 | 1/11 |
| [Blur + shadow + glare](../../datasets/team_photos/crops/BSG) | 3 | 0/3 | 0/3 | 0/3 |

The [source photos](../../datasets/team_photos/raw) and [printed sheet reference](../../datasets/team_photos/references/GT_qr_codes_to_print.jpeg) are with the team dataset. Each matched crop folder contains the registered color crop, grayscale crop, normalized input, and valid-pixel mask. `restored/` contains the frozen RL40 grids and the saved U-Net confidence images, binary outputs, and grids. The separate [20-crop DSG figure set](../../datasets/team_photos/crops/DSG) is outside the 51-case roster.

```bash
python -m experiments.combined.replay_matched_photos
```

The replay recomputes RL40 with the stored radii (7 for B and BG, 11 for severe B, 8 for BS, and 10 for BSG). It checks the frozen RL40 grids and rescores the saved camera U-Net grids with exact-payload decoding and module error over the 441 body modules.

- [Decode and module-error figure](figures/decoding_and_module_error.png)
- [Four severe-blur comparisons](figures/severe_blur_side_by_side.jpg)
- [Processing latency figure](figures/processing_latency.png)
- [Aggregate results](metrics/summary.json), [per-crop records](metrics/results.jsonl), and [run config](metrics/run_config.json)
- [Selection review](metrics/selection_review.json) and [original bundle inventory](manifest.json)

The original inventory and verification files describe the complete archived bundle before pruning. That bundle is available at commit `acca5e1`. The matched crops repeat 20 QR identities across one source capture per condition, and four retained crops have approximate registration.
