# Combined-artifact experiments

The team-photo comparison and the QR-specific loss comparison use different datasets, methods, and scoring.

| Experiment | Entry point | Inputs and metrics |
| --- | --- | --- |
| Matched RL40 and camera-aware U-Net | `python -m experiments.combined.replay_matched_photos` | Frozen 51-crop matched roster. Recompute RL40 from the saved normalized crops, rescore archived U-Net grids, and check exact payloads and whole-body module errors. |
| QR-specific training loss | [Saved optimized results](qr_code_artifacts_optimized/vertified_MER_4_CONDITIONS.csv) | The 200 DSG examples give 0.301% fixed-pattern MER for U-Net ALL and 0.158% for U-Net QR LOSS. |
| Artifact B repair | [Repair evaluator](../shadow/artifact_b/src/evaluate_repair_models.py) | Separate Stage 2 and known-geometry validation. |

After materializing the archived arrays and checkpoints, run the repair experiment in a disposable copy. Its evaluator writes tables, predictions and an audit back into its own package. The first Python command evaluates existing weights. The final commented command retrains.

```bash
artifact_b_run=$(mktemp -d)
cp -R experiments/shadow/artifact_b "$artifact_b_run/"
python "$artifact_b_run/artifact_b/src/evaluate_repair_models.py"
# python "$artifact_b_run/artifact_b/src/train_aligned_repair.py"
```

See the [asset inventory](../../results/README.md) for the missing files and the [Artifact B archive](../shadow/artifact_b/README.md) for the repair settings and validation provenance.
