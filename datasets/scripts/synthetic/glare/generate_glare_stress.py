"""Make a paired lighting stress set from existing synthetic validation identities."""

import argparse
import csv
import shutil
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from .generate_glare_dataset import (
    FIELDS, GRID_MODULES, OUTPUT_DIR, Augmentation, RealisticLighting,
    distort_realistic, lighting_coordinates, save_png,
)


STRESS_DIR = Path("datasets/synthetic/generated/glare_stress")
ARTIFACTS = ("glare", "glare+shadow")


def validation_controls(source):
    with (source / "manifest.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    train = [row for row in rows if row["split"] == "train"]
    if not train:
        raise ValueError("Expected a synthetic manifest with a training split")
    train_ids = {row["qr_id"] for row in train}
    train_payloads = {row["payload"] for row in train}
    controls = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row["split"] != "validation":
            continue
        qr_id = row["qr_id"]
        if qr_id in train_ids or row["payload"] in train_payloads:
            raise ValueError(f"Validation identity or payload overlaps training: {qr_id}")
        controls[qr_id][row["artifact_type"]].append(row)
    return {qr_id: group for qr_id, group in controls.items() if all(key in group for key in ARTIFACTS)}


def source_png(source, row, field):
    path = (source / row[field]).resolve()
    directory = source / "validation" / row["qr_id"]
    if path.parent != directory or not path.is_relative_to(source) or path.suffix != ".png":
        raise ValueError(f"Expected a synthetic validation PNG for {row['qr_id']}: {path}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--identities", type=int, default=24)
    parser.add_argument("--seed", type=int, default=9753)
    args = parser.parse_args()
    if args.identities < 1 or args.seed < 0:
        parser.error("Require a positive identity count and a nonnegative seed")

    source = args.source.resolve()
    controls = validation_controls(source)
    if args.identities > len(controls):
        parser.error(f"Only {len(controls)} validation identities have both glare and glare+shadow controls")
    rng = np.random.default_rng(args.seed)
    chosen = sorted(rng.choice(sorted(controls), size=args.identities, replace=False).tolist())
    augmentation, lighting = Augmentation(), RealisticLighting()
    fields = (*FIELDS, "targeted_finder", "control_pair_id", "control_path", "lighting_seed")

    STRESS_DIR.mkdir(parents=True, exist_ok=False)
    pending = STRESS_DIR / "manifest.csv.partial"
    with pending.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for qr_id in tqdm(chosen, unit="identity", desc="Glare stress set"):
            baseline = [controls[qr_id][artifact][int(rng.integers(len(controls[qr_id][artifact])))]
                        for artifact in ARTIFACTS]
            first = baseline[0]
            for key in ("clean_path", "finder_mask_path", "payload"):
                if first[key] != baseline[1][key]:
                    raise ValueError(f"Inconsistent targets for {qr_id}")
            clean_source = source_png(source, first, "clean_path")
            mask_source = source_png(source, first, "finder_mask_path")
            clean = cv2.imread(str(clean_source), cv2.IMREAD_GRAYSCALE)
            finder = cv2.imread(str(mask_source), cv2.IMREAD_GRAYSCALE)
            if (clean is None or finder is None or clean.shape != finder.shape
                    or clean.shape[0] != clean.shape[1] or clean.shape[0] < GRID_MODULES):
                raise ValueError(f"Invalid aligned targets for {qr_id}")
            x, y = lighting_coordinates(clean.shape[0])
            folder = Path("validation") / qr_id
            (STRESS_DIR / folder).mkdir(parents=True)
            clean_path, mask_path = folder / "clean.png", folder / "finder_mask.png"
            shutil.copyfile(clean_source, STRESS_DIR / clean_path)
            shutil.copyfile(mask_source, STRESS_DIR / mask_path)

            for number, row in enumerate(baseline, start=1):
                artifact = row["artifact_type"]
                pair_id = f"{qr_id}_stress_{number:02d}"
                control = folder / f"control_{number:02d}.png"
                distorted = folder / f"{pair_id}.png"
                shutil.copyfile(source_png(source, row, "distorted_path"), STRESS_DIR / control)
                seed = int(rng.integers(0, 2**32))
                pixels, strength, depth, profile, target = distort_realistic(
                    clean, row["glare_profile"], artifact == "glare+shadow", x, y,
                    np.random.default_rng(seed), augmentation, lighting, force_finder=True,
                )
                save_png(STRESS_DIR / distorted, pixels)
                writer.writerow({
                    "pair_id": pair_id, "qr_id": qr_id, "split": "validation",
                    "payload": row["payload"], "artifact_type": artifact, "glare_profile": profile,
                    "glare_strength": strength, "shadow_depth": depth, "targeted_finder": target,
                    "clean_path": clean_path.as_posix(), "finder_mask_path": mask_path.as_posix(),
                    "distorted_path": distorted.as_posix(), "control_path": control.as_posix(),
                    "control_pair_id": row["pair_id"], "lighting_seed": seed,
                })
    pending.rename(STRESS_DIR / "manifest.csv")
    print(f"Saved {2 * len(chosen)} matched stress/control pairs in {STRESS_DIR}")


if __name__ == "__main__":
    main()
