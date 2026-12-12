"""Generate clean defocus-training QRs and fixed identity-based splits."""

import csv
import json
import random
import string
from pathlib import Path

import numpy as np
import qrcode

from experiments.scripts.paths import DEFOCUS_DATA, PROJECT_ROOT, defocus_manifest_path


OUTPUT_DIR = PROJECT_ROOT / DEFOCUS_DATA

SEED = 42
SPLIT_COUNTS = {"train": 1600, "validation": 200, "test": 200}
PAYLOAD_LENGTH = 14
VERSION = 1
BOX_SIZE = 10
BORDER = 4

FIELDS = [
    "qr_id", "payload", "split", "version", "error_correction",
    "pixels_per_module", "border_modules", "image_path", "module_path",
]


def make_identities(existing_payloads):
    """Choose unique payloads, then assign entire identities to splits."""
    total = sum(SPLIT_COUNTS.values())
    payload_rng = random.Random(SEED)
    used_payloads = set(existing_payloads)
    identities = []

    for number in range(1, total + 1):
        payload = "".join(payload_rng.choices(
            string.ascii_uppercase + string.digits, k=PAYLOAD_LENGTH
        ))
        while payload in used_payloads:
            payload = "".join(payload_rng.choices(
                string.ascii_uppercase + string.digits, k=PAYLOAD_LENGTH
            ))
        used_payloads.add(payload)
        identities.append({
            "qr_id": f"defocus_{number:06d}",
            "payload": payload,
        })

    # Use a separate RNG so payload generation does not affect the split.
    shuffled_ids = [row["qr_id"] for row in identities]
    random.Random(SEED).shuffle(shuffled_ids)

    split_by_id = {}
    start = 0
    for split, count in SPLIT_COUNTS.items():
        for qr_id in shuffled_ids[start:start + count]:
            split_by_id[qr_id] = split
        start += count

    for row in identities:
        row["split"] = split_by_id[row["qr_id"]]

    return identities


def write_manifest(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main():
    # Avoid replacing an existing dataset or silently changing its splits.
    if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):
        raise FileExistsError(
            f"Dataset folder is not empty: {OUTPUT_DIR}\n"
            "Keep the existing split manifests. Choose a new OUTPUT_DIR "
            "if you intend to create a different dataset."
        )

    # Keep the original 20 development payloads out of this new dataset.
    existing_metadata = PROJECT_ROOT / "datasets/team_photos/references/metadata.csv"
    existing_payloads = set()
    if existing_metadata.exists():
        with existing_metadata.open(newline="", encoding="utf-8") as file:
            existing_payloads = {row["payload"] for row in csv.DictReader(file)}

    identities = make_identities(existing_payloads)
    metadata = []

    for number, row in enumerate(identities, start=1):
        qr_id, payload, split = row["qr_id"], row["payload"], row["split"]
        identity_dir = OUTPUT_DIR / split / qr_id
        identity_dir.mkdir(parents=True, exist_ok=True)

        qr = qrcode.QRCode(
            version=VERSION,
            error_correction=qrcode.constants.ERROR_CORRECT_L,
            box_size=BOX_SIZE,
            border=BORDER,
        )
        qr.add_data(payload)
        qr.make(fit=False)

        image_path = identity_dir / f"{qr_id}.png"
        qr.make_image(fill_color="black", back_color="white").save(image_path)

        # Includes the quiet zone; True means a black module.
        modules = np.asarray(qr.get_matrix(), dtype=bool)
        module_path = identity_dir / f"{qr_id}_modules.npy"
        np.save(module_path, modules)

        metadata.append({
            **row,
            "version": qr.version,
            "error_correction": "L",
            "pixels_per_module": BOX_SIZE,
            "border_modules": BORDER,
            # Manifest paths are relative to the project root.
            "image_path": defocus_manifest_path(image_path),
            "module_path": defocus_manifest_path(module_path),
        })

        if number % 100 == 0:
            print(f"Saved {number}/{len(identities)} identities")

    write_manifest(OUTPUT_DIR / "metadata.csv", metadata)
    for split in SPLIT_COUNTS:
        rows = [row for row in metadata if row["split"] == split]
        write_manifest(OUTPUT_DIR / "splits" / f"{split}.csv", rows)
        print(f"{split}: {len(rows)} identities")

    config = {
        "seed": SEED,
        "split_counts": SPLIT_COUNTS,
        "payload_length": PAYLOAD_LENGTH,
        "payload_alphabet": string.ascii_uppercase + string.digits,
        "qr_version": VERSION,
        "error_correction": "L",
        "pixels_per_module": BOX_SIZE,
        "border_modules": BORDER,
        "module_grid_includes_border": True,
        "module_grid_true_means": "black",
        "manifest_paths_relative_to": "project root",
        "excluded_development_payloads": sorted(existing_payloads),
    }
    (OUTPUT_DIR / "generation_config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Dataset saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
