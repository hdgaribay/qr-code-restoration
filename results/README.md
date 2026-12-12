# Asset inventory and report crosswalk

The cleanup starts at merge commit `1f1ef71` on `glare_dataset`. That commit contains local `main`, `origin/main`, `origin/glare_dataset`, and the merged `origin/yungching-artifact-b-shadow`.

The merged tree had dropped one file still present on `origin/main`, the synthetic restored-glare evaluator. It is preserved under `experiments/glare/evaluate_restored_glare.py` and accepts `--input-dir` for the historical restoration layout.

## Inventory before the move

| Original location | Inventory | Current location |
| --- | --- | --- |
| `images/clean`, `cropped_photos`, `photographs` | 20 printed-sheet identities, exact payloads, module arrays, captured sheets and crops | `datasets/team_photos/{references,crops,raw}` |
| `images/{blurred,glared,rl_deconv}` | 20-identity development inputs, including 360 glare images, and saved RL outputs | `datasets/synthetic/development/` and `results/defocus_development/rl_deconv/` |
| `images/{boofcv,boofcv_cropped}` | 106 annotated source photos and 117 selected QR crops | `datasets/boofcv/{raw,crops}` |
| `src/` | 38 source files, including local evaluation candidates | Preparation under `datasets/scripts/` and restoration, training and evaluation under `experiments/` |
| `artifact_b/` | 207 files, including 32 Git LFS pointers for arrays, model weights and the addendum | `experiments/shadow/artifact_b/`, with dataset links under `datasets/` |
| `data/` | Ignored local data and authors' checkout. Local DocSHRNet photo pairs had 92 files. | Pairs under `datasets/team_photos/generated/`. Vendor code is local under `checkpoints/vendor/`. |
| `checkpoints/` and `results/` | Two local weights and 1,691 saved result files, including the camera-aware comparison and synthetic defocus base model | Existing locations. New reruns can write to `results/reproductions/`. |

The matched-photo archive keeps its original selection, config, metrics, reference modules, and the saved grids used by the replay. Source photos and registered inputs are in `datasets/team_photos/{raw,crops}`. The [matched-photo README](real_photo_rl_vs_unet_2026-12-06/README.md) maps the retained files. Archived configs and historical defocus manifests retain their recorded paths. The active defocus loader resolves these paths to the current layout, preserving the four recorded train and validation manifest hashes.

The branch keeps report figures, result tables, per-image records, and the restoration outputs needed for replay. The old defocus development batch can be regenerated, and the archive keeps the nine comparison fixtures. Older tracked galleries and ablation outputs are available in Git history. Locally removed outputs were backed up to the ignored `results/reproductions/pruned-files.tar.gz`.

The BoofCV preprocessing sweep keeps its [aggregate results](boofcv_glare_preprocessing/aggregate.csv), [per-image results](boofcv_glare_preprocessing/per_image.csv), [recorded settings](boofcv_glare_preprocessing/run.json), and two summary figures. To regenerate the detailed comparisons, run:

```bash
python -m experiments.glare.boofcv_glare_sweep --output-dir results/reproductions/boofcv_glare_preprocessing
```

### Weights and data obtained separately

| Asset | Location or source |
| --- | --- |
| Official DocSHRNet | Download the pretrained weights from the [authors' README](https://github.com/shallweiwei/DocSHRNet#2-pre-trained-models). Save them as `checkpoints/docshrnet.pth`. SHA-256 `5f362b9c729922304ba890efa28fc070d6579c5d1b0fe3bcf2e88911ba5fa900`. |
| Camera-aware defocus | Ask the defocus team member for the original runner, augmentation config, and `camera_best.pt`. The expected checkpoint SHA-256 is `16e3ba81fa63ad354fcbc91453bc71470c57ada8bb3daba10d3ba9497e988ed7`. See the [archived run config](real_photo_rl_vs_unet_2026-12-06/metrics/run_config.json). |
| Artifact B | Try `git lfs pull` or request the full shadow reproducibility package from the shadow team member. Restore arrays and weights at the paths listed in the [checksum inventory](../experiments/shadow/artifact_b/audit/SHA256SUMS.csv) and [checkpoint manifest](../experiments/shadow/artifact_b/audit/checkpoint_manifest.csv). For rebuilding the Stage 2 pairs, request the six original `synthetic_shadow_pilot_images_*_of_6` ZIP volumes, `data_manifest.csv`, and sidecars. |
| Earlier glare U-Net runs | Copy the chosen DataHub `best.pt` into its original `results/glare_unet/<run>/` directory. Use the matching stored configs and manifests for the particular pilot. The report glare fallback uses DocSHRNet weights. |
| Other local weights | `checkpoints/shdocs.pkl` and `checkpoints/legacy_unet.pt` remain available in the original local checkout and outside the confirmed report commands. |

## Report results and pending checks

| Report item | Evidence and reproduction status |
| --- | --- |
| Defocus RL40 and camera-aware U-Net | Replayed exact payloads and module errors using the archived normalized crops and saved camera U-Net grids. For B, original/RL40/U-Net were 5/20, 20/20 and 20/20. Severe B was 0/4, 0/4 and 3/4. Live camera inference, preprocessing from raw pixels, and timings need the original runner and weights. |
| Shadow methods | The [Artifact B archive](../experiments/shadow/artifact_b/) keeps the Stage 1/2 methods and validation results. The [QR illumination package](../experiments/shadow/qr_illumination_estimation/) includes original photos and classical restoration results. The exact team-photo U-Net roster and scores behind roughly 8% to 48% still need confirmation. |
| BoofCV shadow | The [saved benchmark table](../experiments/shadow/boofcv_external/results/boofcv_shadow_summary.csv) confirms spatially matched recall across 20 annotated regions in 14 source photos. Raw matched 16/20, U-Net ALL and U-Net QR LOSS each matched 14/20, and the classical methods matched 1–3/20. The separate rectified inventory holds 17 shadow crops. Live neural evaluation requires the frozen checkpoints. |
| Glare photographs | Reproduced the table on 80 G/GS crops with exact payload scoring. Raw 45/80, Method D 59/80, DocSHRNet 55/80, raw → D 61/80, and raw → D → DocSHRNet 62/80. Update the abstract's 75.0% and 77.5% standalone attributions. In this run, 77.5% is the three-stage fallback and 73.8% is Method D alone. |
| BoofCV glare | Reproduced Method D 14/46 and DocSHRNet 18/46 as nonempty OpenCV decodes. These counts use the standard detector. The team-photo table uses the ArUco detector and verifies exact payloads. |
| Combined RL40 and camera-aware U-Net | Replayed on the frozen matched set. BS was 0/13 raw, 1/13 RL40, and 6/13 U-Net. BG was 0/11, 1/11, and 1/11. BSG was 0/3 for each method. The 3 matched BSG crops come from the curated roster. The capture inventory counts 18 triple-artifact crops before this selection. |
| Combined QR-specific loss | The [saved optimized evaluation table](../experiments/combined/qr_code_artifacts_optimized/vertified_MER_4_CONDITIONS.csv) gives 0.301% fixed-pattern MER for U-Net ALL and 0.158% for U-Net QR LOSS across 200 DSG examples. This is separate from the matched-photo run and the Artifact B Stage 2 repair evaluation. |

## Data verification

- Regenerated all 117 BoofCV crops pixel-for-pixel from the versioned corners and photos. The saved inventory selects 54 blurred, 17 shadow, and 46 glare crops.
- Recreated a printable sheet from the reference grids. ArUco crop extraction on the saved `SG2.png` reproduced all 20 frozen crops pixel-for-pixel. The same extractor found zero markers in `DSG_IMG_3362.jpeg`. Replaying the combined comparison uses the original registered crops in the archive.
- Regenerated the synthetic defocus 1,600/200/200 identity split and 20,800/2,600 train/validation blur pairs. The generated manifests matched all four hashes in the base checkpoint config.
- Generated a 30-pair glare smoke set and prepared the G/GS pilot with 38 aligned train pairs, 13 aligned validation pairs, and 16 reserved test crops.
- Regenerated all 3,057 shadow-only pairs and 1,057 triple-artifact Stage 1 pairs. All clean targets, all shadow-only inputs and 1,056 triple-artifact inputs matched their archived pixel hashes. The degraded training row `ALL_train_00611` differed on the local OpenCV build. Strict mode reports the mismatch. For exploratory generation, `--allow-pixel-drift` keeps the row and records both hashes in the manifest. The Stage 1 CSV records version 2-L training and version 3-L validation for these conditions.
- Smoke-tested both classical shadow methods and ZXing-C++ on two preserved synthetic examples. The team-photo and BoofCV shadow tables remain pending.
- Checked 3,307 pre-existing data, checkpoint and result file hashes after the moves. All matched.

## DocSHRNet setup

From the repository root, clone the pinned upstream implementation and save the pretrained checkpoint linked in its README as `checkpoints/docshrnet.pth`.

```bash
git clone https://github.com/shallweiwei/DocSHRNet.git checkpoints/vendor/DocSHRNet
git -C checkpoints/vendor/DocSHRNet checkout 22e1116f55c6870c145a23461ea44389e78008e7
```

## Prepare data

The preparation scripts live in `datasets/scripts/`. The `experiments.scripts` module path links to them and leaves the `datasets` import available for the Hugging Face downloader.

The generated datasets stay local under `datasets/synthetic/generated/`. If you already generated them on DataHub under `data/synthetic/`, copy each dataset directory into the new location with its manifest.

```bash
# Defocus. Preserves 1,600/200/200 identities. Train and validation pairs only.
python -m experiments.scripts.synthetic.defocus.generate_qr
python -m experiments.scripts.synthetic.defocus.blur_qr --splits train validation

# Glare. 9,000 train and 1,000 validation pairs, separated by identity.
# Of those, 7,200 train and 800 validation pairs have glare alone.
python -m experiments.scripts.synthetic.glare.generate_glare_dataset
python -m experiments.scripts.synthetic.glare.generate_glare_dataset --lighting realistic
python -m experiments.scripts.synthetic.glare.generate_glare_stress

# Shadow-only and triple-artifact Stage 1 pairs, from the frozen manifests.
python -m pip install zxing-cpp==3.1.1
python -m experiments.scripts.synthetic.shadow.generate
python -m experiments.scripts.synthetic.combined.generate --split validation
# To export the full triple-artifact set with pixel differences flagged:
# python -m experiments.scripts.synthetic.combined.generate --allow-pixel-drift \
#   --output-dir datasets/synthetic/generated/artifact_b_combined_full

# Team sheet and an example raw capture. New files go under generated/.
python -m experiments.scripts.team_photos.generate_sheet
python -m experiments.scripts.team_photos.crop_photo --photo datasets/team_photos/raw/SG2.png --label GS

# Rectify the report's 117 crops from the versioned photos and annotations.
python -m experiments.scripts.boofcv.boofcv_crop --inventory datasets/boofcv/crops
```

To retrieve a fresh copy of the BoofCV source and corners from [the benchmark mirror](https://huggingface.co/datasets/devmandan/boofcv-qr-images-v2), use the following. For report reproduction, use the versioned raw inputs above. The original download revision was unrecorded.

```bash
python -m pip install datasets
python -m experiments.scripts.boofcv.boofcv_download
python -m experiments.scripts.boofcv.boofcv_corners
python -m experiments.scripts.boofcv.boofcv_crop --raw-root datasets/boofcv/generated/raw \
  --inventory datasets/boofcv/crops --output-dir datasets/boofcv/generated/downloaded_crops
```

## Additional experiments

**BoofCV glare.** Method D uses no weights. DocSHRNet reuses the pretrained weights. Both use standard OpenCV `QRCodeDetector.detectAndDecode` and count nonempty payloads because this snapshot has no reference payloads.

```bash
python -m experiments.glare.otsu_thresholding
python -m experiments.glare.evaluate_docshrnet --checkpoint checkpoints/docshrnet.pth
```

**Synthetic defocus development validation.** After generating the train and validation data, use the published epoch-2 weights and saved U-Net scores. The command checks checkpoint and manifest hashes and reruns the RL comparisons.

```bash
python -m experiments.defocus.compare_defocus_methods \
  --unet-run results/defocus_unet/full_1600train_200val_10epochs_seed42 \
  --output-dir results/reproductions/synthetic_defocus
```

**Optional retraining.** This trains the base synthetic model using the recorded 10-epoch run budget, which selected epoch 2. See [pilot setup notes](../experiments/SETUP.txt) for the separate glare U-Net training and fine-tuning pilots. Neither is required for the report glare fallback or the matched-photo replay.

```bash
python -m experiments.defocus.train_defocus --epochs 10 --batch-size 4 \
  --train-identities 1600 --validation-identities 200 --device cpu --threads 4 \
  --memory-format channels_last --output-dir results/reproductions/defocus_retrain
```
