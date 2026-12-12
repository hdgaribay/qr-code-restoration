"""Regenerate shadow-only pairs from the frozen Artifact B Stage 1 manifest."""

import argparse
import csv
import hashlib
from pathlib import Path

import cv2
import numpy as np

from experiments.scripts.paths import PROJECT_ROOT


ARTIFACT_B = PROJECT_ROOT / "experiments/shadow/artifact_b"
MANIFEST = ARTIFACT_B / "source/experiment/data/stage1_pairs_manifest.csv"


def main(condition="S", artifact="shadow"):
    parser = argparse.ArgumentParser(description=f"Regenerate recorded Artifact B Stage 1 {artifact} pairs")
    parser.add_argument("--output-dir", type=Path, default=Path(f"datasets/synthetic/generated/artifact_b_{artifact}"))
    parser.add_argument("--split", choices=("train", "validation"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--allow-pixel-drift", action="store_true",
                        help="Keep degraded images whose pixel hashes differ from the archive")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.output_dir.exists():
        parser.error(f"Use a new output directory: {args.output_dir}")

    # Reuse the archived functions. The runner imports ZXing-C++ for its evaluation stages.
    from experiments.shadow.artifact_b.source.experiment.src.stage1_stage2 import ideal_canvas, impair, qr_matrix

    with MANIFEST.open(newline="", encoding="utf-8") as file:
        rows = [row for row in csv.DictReader(file)
                if row["impairments"] == condition and (args.split is None or row["split"] == args.split)]
    rows = rows[:args.limit]
    if not rows:
        raise ValueError("No matching manifest entries")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    drifted = 0
    with (args.output_dir / "manifest.csv.partial").open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=[*rows[0], "regenerated_x_sha256", "degraded_hash_matches",
                                                 "degraded_path", "clean_path"])
        writer.writeheader()
        for row in rows:
            clean = ideal_canvas(qr_matrix(row["payload"]))
            degraded, *_ = impair(clean, condition, np.random.default_rng(int(row["seed"])))
            if hashlib.sha256(clean.tobytes()).hexdigest() != row["target_sha256"]:
                raise ValueError(f"Clean target differs from archived {row['synthetic_id']}")
            regenerated_hash = hashlib.sha256(degraded.tobytes()).hexdigest()
            matches = regenerated_hash == row["x_sha256"]
            if not matches and not args.allow_pixel_drift:
                raise ValueError(f"Degraded pixels differ from archived {row['synthetic_id']}. "
                                 "Use --allow-pixel-drift for an exploratory export with both hashes.")
            row["regenerated_x_sha256"] = regenerated_hash
            row["degraded_hash_matches"] = matches
            drifted += not matches
            for name, pixels in (("degraded", degraded), ("clean", clean)):
                relative = Path(row["split"]) / row["variant"] / row["synthetic_id"] / f"{name}.png"
                destination = args.output_dir / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                if not cv2.imwrite(str(destination), pixels):
                    raise OSError(f"Could not write {destination}")
                row[f"{name}_path"] = relative.as_posix()
            writer.writerow(row)
    (args.output_dir / "manifest.csv.partial").rename(args.output_dir / "manifest.csv")
    print(f"Regenerated {len(rows)} pairs in {args.output_dir}. "
          f"{len(rows) - drifted} match the archived pixel hashes. {drifted} degraded images differ.")


if __name__ == "__main__":
    main()
