# Real-photo QR restoration: RL vs camera-aware U-Net

Results from the matched comparison evaluated on 6 December 2026. This folder is self-contained for browsing on GitHub or locally. All image and document links are relative.

**Main finding:** U-Net plus shared QR grid readout helped most with blur + shadow and severe blur. Both primary methods recovered all blur-only crops. Glare remained difficult, and neither decoded the three triple-impairment crops.

## Results

B = blur, S = shadow, G = glare. The U-Net is the improved **600-step camera-aware fine-tuned checkpoint**, rather than the original blur-only model. RL40 is Richardson–Lucy with 40 fixed iterations. Primary rates below include the same normalization, threshold, and known-grid readout.

| Condition | N | Normalization + grid control | RL40 + grid | U-Net + grid | RL40 mean MER | U-Net mean MER |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Blur](comparisons/B/README.md) | 20 | 1/20 (5.0%) | 20/20 (100.0%) | 20/20 (100.0%) | 0.00% | 0.00% |
| [Blur + shadow](comparisons/BS/README.md) | 13 | 0/13 (0.0%) | 1/13 (7.7%) | 6/13 (46.2%) | 3.75% | 2.25% |
| [Blur + glare](comparisons/BG/README.md) | 11 | 0/11 (0.0%) | 1/11 (9.1%) | 1/11 (9.1%) | 6.20% | 7.36% |
| [Blur + shadow + glare](comparisons/BSG/README.md) | 3 | 0/3 (0.0%) | 0/3 (0.0%) | 0/3 (0.0%) | 26.53% | 25.09% |
| [Severe blur](comparisons/B_severe/README.md) | 4 | 0/4 (0.0%) | 0/4 (0.0%) | 3/4 (75.0%) | 5.84% | 0.74% |

MER = incorrect voted body modules / 441; quiet zone excluded. Decode success requires the exact expected payload. Failures remain in the denominator. No target values or finder templates are used to fill predicted modules.

![Exact-payload decoding and module error by condition](figures/fig1_condition_comparison.png)

## Browse every comparison

Each condition README displays its complete set of included side-by-side panels, with per-crop direct/grid decode outcomes and module error. These READMEs render directly on GitHub. For the HTML gallery, download/clone the folder and open [index.html](index.html) in a browser; GitHub's regular file viewer shows HTML source.

| Condition | Source photograph | Included comparisons |
| --- | --- | ---: |
| [Blur](comparisons/B/README.md) | [D_IMG_3344.jpeg](source_photos/D_IMG_3344.jpeg) | 20 |
| [Blur + shadow](comparisons/BS/README.md) | [DS_IMG_3353.jpeg](source_photos/DS_IMG_3353.jpeg) | 13 |
| [Blur + glare](comparisons/BG/README.md) | [DG_IMG_3359.jpeg](source_photos/DG_IMG_3359.jpeg) | 11 |
| [Blur + shadow + glare](comparisons/BSG/README.md) | [DSG_IMG_3362.jpeg](source_photos/DSG_IMG_3362.jpeg) | 3 |
| [Severe blur](comparisons/B_severe/README.md) | [D_severe_partial_IMG_3345.jpeg](source_photos/D_severe_partial_IMG_3345.jpeg) | 4 |

The seven columns in each full comparison are **camera RGB crop → shared normalized input → RL40 direct binary → U-Net direct binary → RL40 grid → U-Net grid → digital reference**. Full-resolution PNGs and continuous restoration displays are retained in `crops/<condition>/<qr_id>/`.

### Severe-blur mapping

IMG_3345 contains four complete codes: **0010, 0011, 0014, and 0015**, at rows 3–4 and columns 2–3 of the supplied 5×4 reference sheet. Partially framed neighboring codes are excluded. U-Net + grid decodes 0010, 0011, and 0014; RL40 + grid decodes none.

![All four complete severe-blur crops](figures/fig3_all_severe_blur.png)

## Files and figures

```text
real_photo_rl_vs_unet_2026-12-06/
├── README.md                 # GitHub overview, results and navigation
├── index.html                # Full local gallery
├── comparisons/              # All 51 labeled panels and condition READMEs
├── crops/                    # Lossless camera inputs and every saved method output
├── source_photos/            # Five selected source photographs + digital sheet
├── figures/                  # Charts and selected comparisons, PNG/SVG
├── metrics/                  # Condition summaries, per-crop records, settings and audit
├── reference_modules/        # Twenty digital 21×21 module arrays and identity mapping
├── reports/                  # Editable report, slide notes, captions and metric guide
└── manifest.json             # File inventory, sizes and SHA-256 checksums
```

### Report and presentation

- [Editable Results and Discussion (.docx)](reports/Results_and_Discussion.docx)
- [Copyable report text](reports/Results_and_Discussion.txt)
- [Six-slide outline and speaker notes](reports/Presentation_Slide_Outline.txt)
- [Figure captions](reports/Figure_Captions.txt)
- [Metrics guide and supporting tables](reports/Metrics_Guide.txt)
- [Figure 1a: decoding rates](figures/fig1a_decode_rates.png) ([SVG](figures/fig1a_decode_rates.svg))
- [Figure 1b: mean module error](figures/fig1b_module_error.png) ([SVG](figures/fig1b_module_error.svg))
- [Figure 2: U-Net-only, RL-only and shared-failure examples](figures/fig2_selected_outcomes.png)
- [Figure 3: all severe-blur crops](figures/fig3_all_severe_blur.png)
- [Figure 4: CPU processing latency](figures/fig4_processing_latency.png)

## Methods and interpretation

Same 51 crops, 290×290 pixels, input-only `local_range_51` normalization, no additional gamma, fixed 0.5 threshold and identical majority voting over the known 21×21 grid. RL uses fixed input-estimated disk radii B=7, BS=8, BG=7, BSG=10, severe B=11 pixels. RL20 is a fixed sensitivity run; RL40 is the primary baseline. [All settings](metrics/run_config.json), [all metrics](metrics/summary.json), and [per-crop records](metrics/results.jsonl) are retained. Paths in the records resolve relative to this folder.

Grid readout is a material part of the result: U-Net BS decoding changes from 0/13 direct binary outputs to 6/13 after grid rendering; severe-blur decoding changes from 2/4 to 3/4. MER already uses voted modules, so grid rendering can improve decoding without changing that metric.

Median CPU processing latency is RL20 **63.26 ms**, U-Net **84.05 ms**, and RL40 **109.93 ms** per crop. Processing includes normalization, restoration, thresholding and readout, but excludes decoding, file I/O, model loading, PSF calibration and training. See the metric guide for IQRs and the timing setup.

### Limits of this pilot

- One source photograph per condition; 51 correlated crops repeat only 20 QR identities.
- BSG has three crops and severe blur has four. Condition subsets and blur severity differ.
- Five identity groups informed earlier preprocessing. The other 15 groups are a previously seen audit, not an untouched final test.
- Registration uses the reference sheet and readout uses known version-1 geometry; four retained crops have approximate registration.
- Shared preprocessing was originally chosen primarily for U-Net. It is fixed here, not independently optimized for RL; nonlinear normalization can mismatch RL's convolution model.
- The reference is digital, not a matched clean camera photograph. Primary metrics are exact-payload decoding, module error and processing latency.

Treat these as descriptive condition-specific results, without claims of population accuracy or statistical significance. The [frozen eligibility review](metrics/selection_review.json) retains only cases where every named impairment visibly intersects the QR body.

## Provenance and Git use

This is a results publication folder. No training or restoration was rerun during packaging. Copied images and reports are byte-identical to their local sources. Machine-specific absolute paths in JSON have been replaced with local-source placeholders. The original experiment and its verification remain unchanged; [original-run verification](metrics/original_run_verification.json) describes that original bundle, including its model checks. Model weights and raw training data are not included here.

The folder is outside the repository's ignored `data/` tree. To commit just this results collection from the repository root:

```sh
git add results/real_photo_rl_vs_unet_2026-12-06
git diff --cached --stat
git commit -m "Add matched real-photo RL and U-Net results"
git push
```

These commands are instructions for the repository owner; this packaging task does not create a commit or push to the remote. No Git LFS setup is needed for this collection's individual file sizes. `manifest.json` records an inventory and hashes for transfer verification.
