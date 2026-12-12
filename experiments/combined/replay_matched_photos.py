"""Recompute the archived matched-photo RL40 grids and rescore the camera U-Net grids."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import cv2
import numpy as np

from experiments.defocus.compare_defocus_methods import decode, restore_rl


ARCHIVE = Path("results/real_photo_rl_vs_unet_2026-12-06")
CROP_ROOT = Path("datasets/team_photos/crops")
CONDITIONS = {"B": 20, "B_severe": 4, "BS": 13, "BG": 11, "BSG": 3}


def read_gray(path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None or image.shape != (290, 290):
        raise ValueError(f"Expected a 290×290 grayscale crop at {path}")
    return image


def grid_vote(black):
    modules = black[40:250, 40:250].reshape(21, 10, 21, 10).sum(axis=(1, 3)) > 50
    body = np.repeat(np.repeat(np.where(modules, 0, 255).astype(np.uint8), 10, axis=0), 10, axis=1)
    return np.pad(body, 40, constant_values=255)


def read_case_image(archive, crop_root, case, name):
    recorded = Path(case["files"][name])
    source = archive / recorded
    if source.is_file():
        return read_gray(source)
    root = crop_root if name in ("raw_gray", "normalized_gray") else archive / "restored"
    return read_gray(root / recorded.relative_to("crops"))


def main(default_conditions=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--crop-root", type=Path, default=CROP_ROOT)
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=default_conditions or list(CONDITIONS))
    args = parser.parse_args()
    cases = [json.loads(line) for line in (args.archive / "metrics/results.jsonl").read_text().splitlines()]
    if len(cases) != len({case["pair_id"] for case in cases}):
        raise ValueError("Duplicate pair IDs in the frozen roster")

    detector = cv2.QRCodeDetector()
    summary = defaultdict(lambda: defaultdict(int))
    for case in cases:
        condition = case["condition"]
        if condition not in args.conditions:
            continue
        pixels = {name: read_case_image(args.archive, args.crop_root, case, name)
                  for name in ("raw_gray", "normalized_gray", "rl40_grid", "unet_grid")}
        restored = restore_rl(pixels["normalized_gray"].astype(np.float64) / 255, case["psf_radius_px"], 40)
        rl_grid = grid_vote((1 - restored).astype(np.float32) > 0.5)
        if not np.array_equal(rl_grid, pixels["rl40_grid"]):
            raise ValueError(f"RL40 grid differs for {case['pair_id']}")
        reference = np.load(args.archive / "reference_modules" / f"{case['qr_id']}.npy", allow_pickle=False)
        scores = summary[condition]
        scores["n"] += 1
        for key in ("raw_gray", "rl40_grid", "unet_grid"):
            result = decode(detector, pixels[key], case["expected_payload"])
            if result["outcome"] != case["methods"][key]["outcome"]:
                raise ValueError(f"Decode differs for {case['pair_id']} {key}: {result['outcome']}")
            scores[key] += result["outcome"] == "correct"
            if key != "raw_gray":
                errors = np.count_nonzero((pixels[key][45:250:10, 45:250:10] < 128) != reference)
                if errors != case["methods"][key]["module_errors"]:
                    raise ValueError(f"Module errors differ for {case['pair_id']} {key}")
                scores[f"{key}_module_errors"] += int(errors)

    print("RL40 recomputed from archived normalized inputs. Camera U-Net rescored from saved grids.")
    for condition in args.conditions:
        matched = summary[condition]
        if matched["n"] != CONDITIONS[condition]:
            raise ValueError(f"Unexpected denominator for {condition}: {matched['n']}")
        print(condition, json.dumps(matched))


if __name__ == "__main__":
    main()
