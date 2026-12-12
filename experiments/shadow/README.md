# Cast-shadow experiments

The [Artifact B archive](artifact_b/README.md) contains the classical and QR-aware methods, the SINGLE/ALL U-Nets, the structure-weighted loss, original configs, validation logs, and candidate checkpoints. The [prior methods](artifact_b/source/prior_project/ArtifactB_Next_Research/src/methods.py) implement the morphological background estimate, QR-aware illumination fitting, and thresholding. The [Stage 1/2 runner](artifact_b/source/experiment/src/stage1_stage2.py) implements the shadow training and validation candidates.

The [BoofCV external evaluation](boofcv_external/results/boofcv_shadow_summary.csv) reports spatially matched recall over 20 annotated regions in 14 photos. The [illumination estimation package](qr_illumination_estimation/) contains original photographs and classical restoration results. The report's team-photo U-Net roster and scores still need confirmation. See the [report crosswalk](../../results/README.md#report-results-and-pending-checks).

With the LFS assets materialized and `zxing-cpp==3.1.1` installed, the historical validation candidate can be evaluated using existing weights in a scratch copy. The commented command retrains and requires the prepared Stage 1/2 data.

```bash
artifact_b_run=$(mktemp -d)
cp -R experiments/shadow/artifact_b "$artifact_b_run/"
python "$artifact_b_run/artifact_b/source/experiment/src/stage1_stage2.py" --stage evaluate
# python "$artifact_b_run/artifact_b/source/experiment/src/stage1_stage2.py" --stage train --stage1-steps 240 --stage2-steps 240
```
