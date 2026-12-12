"""Create paired defocus examples without changing identity split assignments."""

from experiments.scripts.paths import DEFOCUS_DATA, PROJECT_ROOT, defocus_manifest_path, resolve_path

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.signal import fftconvolve

from experiments.scripts.synthetic.defocus.defocus import disk_psf


DATASET_DIR = PROJECT_ROOT / DEFOCUS_DATA
SPLITS = ("train", "validation", "test")
FIELDS = [
    "pair_id", "qr_id", "payload", "split", "blur_radius_px",
    "blurred_image_path", "clean_image_path", "module_path", "version",
    "error_correction", "pixels_per_module", "border_modules",
]


def blur_image(image, radius):
    """Convolve a grayscale float image with a disk, assuming white surroundings."""
    if radius < 0:
        raise ValueError("PSF radius must be nonnegative.")
    if radius == 0:
        return image.copy()

    psf = disk_psf(radius)
    padded = np.pad(image, radius, mode="constant", constant_values=1.0)
    # White padding plus valid convolution matches the original same-size,
    # white-boundary convolve2d model, up to floating-point roundoff.
    return fftconvolve(padded, psf, mode="valid")


def load_identity_splits():
    """Check all saved splits before generating any image variants."""
    with (DATASET_DIR / "metadata.csv").open(newline="", encoding="utf-8") as file:
        metadata = list(csv.DictReader(file))
    config = json.loads((DATASET_DIR / "generation_config.json").read_text())
    splits = {}
    seen_ids, seen_payloads = set(), set()

    for split in SPLITS:
        path = DATASET_DIR / "splits" / f"{split}.csv"
        with path.open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        if len(rows) != config["split_counts"][split]:
            raise ValueError(f"Unexpected identity count in {path}")
        if rows != [row for row in metadata if row["split"] == split]:
            raise ValueError(f"Split manifest differs from metadata: {path}")

        for row in rows:
            if row["split"] != split:
                raise ValueError(f"Incorrect split label for {row['qr_id']}")
            if row["qr_id"] in seen_ids or row["payload"] in seen_payloads:
                raise ValueError(f"Repeated identity or payload: {row['qr_id']}")
            seen_ids.add(row["qr_id"])
            seen_payloads.add(row["payload"])

            identity_dir = DATASET_DIR / split / row["qr_id"]
            image_path = resolve_path(row["image_path"])
            module_path = resolve_path(row["module_path"])
            if image_path.parent != identity_dir or module_path.parent != identity_dir:
                raise ValueError(f"Reference paths are in the wrong split: {row['qr_id']}")
            if not image_path.is_file() or not module_path.is_file():
                raise FileNotFoundError(f"Missing reference for {row['qr_id']}")

        splits[split] = rows

    if len(seen_ids) != len(metadata):
        raise ValueError("Metadata contains identities outside the saved splits.")
    return splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS))
    parser.add_argument("--radii", nargs="+", type=int, default=list(range(13)))
    args = parser.parse_args()
    if any(radius < 0 for radius in args.radii):
        parser.error("Radii must be nonnegative integers.")
    if len(set(args.radii)) != len(args.radii) or len(set(args.splits)) != len(args.splits):
        parser.error("Do not repeat radii or splits.")
    radii = sorted(args.radii)

    identities = load_identity_splits()
    output_root = DATASET_DIR / "blurred"
    pair_dir = DATASET_DIR / "pairs"

    # Refuse to overwrite either existing pairs or partial previous outputs.
    for split in args.splits:
        if (output_root / split).exists() or (pair_dir / f"{split}.csv").exists():
            raise FileExistsError(
                f"Blur outputs already exist for {split}. "
                "Inspect and preserve the existing dataset before regenerating."
            )

    pair_dir.mkdir(parents=True, exist_ok=True)
    for split in args.splits:
        manifest_path = pair_dir / f"{split}.csv"
        with manifest_path.open("x", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=FIELDS)
            writer.writeheader()

            for index, row in enumerate(identities[split], start=1):
                qr_id = row["qr_id"]
                with Image.open(resolve_path(row["image_path"])) as clean:
                    image = np.asarray(clean.convert("L"), dtype=np.float64) / 255.0

                for radius in radii:
                    blurred = blur_image(image, radius)
                    pixels = (np.clip(blurred, 0.0, 1.0) * 255).round().astype(np.uint8)
                    radius_dir = output_root / split / qr_id / f"r{radius}"
                    radius_dir.mkdir(parents=True, exist_ok=True)
                    output_path = radius_dir / f"{qr_id}_blur_r{radius}.png"
                    Image.fromarray(pixels).save(output_path)

                    writer.writerow({
                        "pair_id": f"{qr_id}_r{radius}",
                        "qr_id": qr_id,
                        "payload": row["payload"],
                        "split": split,
                        "blur_radius_px": radius,
                        "blurred_image_path": defocus_manifest_path(output_path),
                        "clean_image_path": row["image_path"],
                        "module_path": row["module_path"],
                        "version": row["version"],
                        "error_correction": row["error_correction"],
                        "pixels_per_module": row["pixels_per_module"],
                        "border_modules": row["border_modules"],
                    })

                if index % 100 == 0:
                    print(f"{split}: {index}/{len(identities[split])} identities", flush=True)

        config = {
            "split": split,
            "identity_count": len(identities[split]),
            "pair_count": len(identities[split]) * len(radii),
            "radii_px": radii,
            "psf": "normalized uniform disk",
            "convolution": "fftconvolve, white padding, valid output",
            "boundary_intensity": 1.0,
            "noise_added": False,
            "output_dtype": "uint8",
            "input_target_geometry": "unchanged, no resizing",
            "manifest_paths_relative_to": "project root",
        }
        (pair_dir / f"{split}_config.json").write_text(
            json.dumps(config, indent=2) + "\n", encoding="utf-8"
        )
        print(f"{split}: saved {config['pair_count']} pairs to {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
