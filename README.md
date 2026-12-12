## Repository organization

```text
datasets/
  boofcv/       Benchmark photos, annotations, and rectified crops
  synthetic/    Development images and generated splits
  team_photos/  Raw captures, registered crops, and payload references
  scripts/      Dataset generation and crop preparation
experiments/
  defocus/      Richardson–Lucy, compact U-Net, and matched-photo replay
  shadow/       Classical and learned methods and the Artifact B archive
  glare/        Method D, DocSHRNet, and fallback evaluation
  combined/     Matched-photo comparison and QR-specific loss notes
  common/       Shared QR decoding and geometry
  scripts      Module link to datasets/scripts/
checkpoints/    Local pretrained weights
results/        Report tables, figures, and archived evaluation outputs
```

# ECE253 QR restoration

Reproduce the paper’s matched-photo and glare results from the repository root. Both commands use the checked-in evaluation crops.

## Setup

Use Python 3.12 and install the [project dependencies](requirements.txt).

```bash
python -m pip install -r requirements.txt
```

## Run the paper comparisons

**1. Defocus and combined artifacts.** This recomputes RL40 and scores the saved camera-aware U-Net outputs for all 51 matched crops.

```bash
python -m experiments.combined.replay_matched_photos
```

**2. Glare on 80 team photos.** First follow the [DocSHRNet setup](results/README.md#docshrnet-setup) to get the pretrained checkpoint and code.

```bash
python -m experiments.glare.docshrnet_photo_experiments --output-dir results/reproductions/team_glare
```

Expected exact decodes are **45/80 original, 59/80 Method D, 55/80 DocSHRNet, and 62/80 with the fallback**. The command saves aggregate and per-crop CSVs. Use a fresh output directory for each run.

## Browse the saved evidence

- [Defocus and combined-artifact results](results/real_photo_rl_vs_unet_2026-12-06/README.md)
- [Glare results CSV](results/docshrnet_photo_experiments/pipeline/aggregate.csv)
- [Dataset preparation, BoofCV, and other experiments](results/README.md#prepare-data)

The [report crosswalk](results/README.md#report-results-and-pending-checks) links to the saved BoofCV shadow and QR-specific loss tables. The exact team-photo roster behind the reported shadow-only U-Net result still needs confirmation.
