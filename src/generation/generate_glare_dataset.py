"""Generate aligned synthetic glare pairs and finder targets for QR restoration."""

import argparse
import csv
import json
import string
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import qrcode
from tqdm import tqdm

from .generate_qr import BORDER, BOX_SIZE, PAYLOAD_LENGTH, VERSION


OUTPUT_DIR = Path("data/synthetic/glare")
CLEAN_MANIFEST = Path("images/clean/metadata.csv")
PHOTO_DIR = Path("images/cropped_photos")
SYMBOL_MODULES = 21 + 4 * (VERSION - 1)
GRID_MODULES = SYMBOL_MODULES + 2 * BORDER
PROFILES = ("localized", "window", "smooth", "speckled")
FIELDS = (
    "pair_id", "qr_id", "split", "payload", "artifact_type", "glare_profile",
    "glare_strength", "shadow_depth", "distorted_path", "clean_path", "finder_mask_path",
)


@dataclass(frozen=True)
class Augmentation:
    # Positions, scales, and feather widths are fractions of the image side.
    center_range: tuple = (0.13, 0.87)
    localized_sigma: tuple = (0.035, 0.16)
    smooth_sigma: tuple = (0.18, 0.36)
    roundness: tuple = (0.24, 1.0)
    window_width: tuple = (0.12, 0.47)
    window_height: tuple = (0.08, 0.35)
    window_feather: tuple = (0.008, 0.035)
    glare_strength: tuple = (0.38, 1.25)
    speckle_grid: tuple = (18, 57)
    shadow_depth: tuple = (0.28, 0.68)
    shadow_feather: tuple = (0.012, 0.09)
    black_level: tuple = (0.02, 0.09)
    white_level: tuple = (0.76, 0.98)


def excluded_identities(extra_manifests):
    ids, payloads = set(), set()
    for path in (CLEAN_MANIFEST, *extra_manifests):
        with path.open(newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            if not {"qr_id", "payload"}.issubset(reader.fieldnames or ()):
                raise ValueError(f"Expected qr_id and payload columns in {path}")
            for row in reader:
                if not row["qr_id"] or not row["payload"]:
                    raise ValueError(f"Empty identity or payload in {path}, line {reader.line_num}")
                ids.add(row["qr_id"])
                payloads.add(row["payload"])

    photo_ids = {path.parent.name for path in PHOTO_DIR.glob("*/qr_*/*.png")}
    missing = photo_ids - ids
    if missing:
        raise ValueError(f"Add held-out payloads for {sorted(missing)} with --exclude-manifest")
    return ids, payloads


def render_targets(payload, resolution):
    qr = qrcode.QRCode(
        version=VERSION, error_correction=qrcode.constants.ERROR_CORRECT_L, border=BORDER
    )
    qr.add_data(payload)
    qr.make(fit=False)
    modules = np.asarray(qr.get_matrix(), dtype=bool)
    finder = np.zeros_like(modules)
    far = BORDER + SYMBOL_MODULES - 7
    for y, x in ((BORDER, BORDER), (BORDER, far), (far, BORDER)):
        finder[y:y + 7, x:x + 7] = modules[y:y + 7, x:x + 7]

    # Keep whole-pixel modules at any resolution and center both targets identically.
    box = resolution // GRID_MODULES
    spare = resolution - box * GRID_MODULES
    padding = (spare // 2, spare - spare // 2)
    clean = np.repeat(np.repeat(~modules, box, axis=0), box, axis=1)
    mask = np.repeat(np.repeat(finder, box, axis=0), box, axis=1)
    clean = np.pad(clean, padding, constant_values=True)
    mask = np.pad(mask, padding, constant_values=False)
    return clean.astype(np.uint8) * 255, mask.astype(np.uint8) * 255


def glare_mask(profile, x, y, rng, config):
    cx, cy = rng.uniform(*config.center_range, size=2)
    angle = rng.uniform(0, np.pi)
    dx, dy = x - cx, y - cy
    u = dx * np.cos(angle) + dy * np.sin(angle)
    v = -dx * np.sin(angle) + dy * np.cos(angle)

    if profile == "window":
        width = rng.uniform(*config.window_width)
        height = rng.uniform(*config.window_height)
        window = ((np.abs(u) < width / 2) & (np.abs(v) < height / 2)).astype(np.float32)
        sigma = rng.uniform(*config.window_feather) * window.shape[0]
        return cv2.GaussianBlur(window, (0, 0), sigma)

    size_range = config.localized_sigma if profile == "localized" else config.smooth_sigma
    major = rng.uniform(*size_range)
    minor = major * rng.uniform(*config.roundness)
    envelope = np.exp(-0.5 * ((u / major) ** 2 + (v / minor) ** 2))
    if profile == "speckled":
        side = int(rng.integers(config.speckle_grid[0], config.speckle_grid[1] + 1))
        flecks = cv2.resize(rng.random((side, side), dtype=np.float32), envelope.shape[::-1])
        envelope *= 0.28 + 0.72 * flecks**3
    return envelope


def distort(clean, profile, shadow, x, y, rng, config):
    surface = np.where(
        clean > 0, rng.uniform(*config.white_level), rng.uniform(*config.black_level)
    ).astype(np.float32)
    depth = 0.0
    if shadow:
        angle = rng.uniform(0, 2 * np.pi)
        edge = (x - 0.5) * np.cos(angle) + (y - 0.5) * np.sin(angle)
        edge -= rng.uniform(-0.24, 0.24)
        penumbra = 0.5 + 0.5 * np.tanh(edge / rng.uniform(*config.shadow_feather))
        depth = rng.uniform(*config.shadow_depth)
        surface *= 1 - depth * penumbra

    # Screen blend like glare_qr.py, with variable tint and a mix of soft and clipped peaks.
    strength = rng.uniform(*config.glare_strength)
    mask = glare_mask(profile, x, y, rng, config)
    tint = rng.uniform(0.85, 1.0, size=3).astype(np.float32)
    opacity = np.clip(mask[:, :, None] * strength * tint, 0, 1)
    lit = 1 - (1 - surface[:, :, None]) * (1 - opacity)
    return np.rint(lit * 255).astype(np.uint8), strength, depth


def save_png(path, pixels):
    if not cv2.imwrite(str(path), pixels):
        raise OSError(f"Could not save {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--identities", type=int, default=1000)
    parser.add_argument("--variants", type=int, default=10, help="Glare images per identity")
    parser.add_argument("--resolution", type=int, default=GRID_MODULES * BOX_SIZE)
    parser.add_argument("--seed", type=int, default=253)
    parser.add_argument("--shadow-fraction", type=float, default=0.2)
    parser.add_argument(
        "--exclude-manifest", action="append", type=Path, default=[],
        help="Additional held-out CSV with qr_id and payload columns. Can be repeated.",
    )
    args = parser.parse_args()
    if args.identities < 2 or args.variants < 1 or args.resolution < GRID_MODULES:
        parser.error(f"Require at least two identities, one variant, and {GRID_MODULES} pixels per side")
    if args.seed < 0 or not 0 <= args.shadow_fraction <= 1:
        parser.error("Require a nonnegative seed and a shadow fraction between 0 and 1")

    excluded_ids, used_payloads = excluded_identities(args.exclude_manifest)
    seeds = np.random.SeedSequence(args.seed).spawn(3)
    payload_rng, split_rng, glare_rng = map(np.random.default_rng, seeds)
    validation_count = min(args.identities - 1, max(1, round(args.identities * 0.1)))
    validation = set(split_rng.permutation(args.identities)[:validation_count])
    alphabet = list(string.ascii_uppercase + string.digits)
    config = Augmentation()
    coordinates = (np.arange(args.resolution, dtype=np.float32) + 0.5) / args.resolution
    x, y = coordinates[None, :], coordinates[:, None]
    shadow_count = round(args.variants * args.shadow_fraction)

    # Reserve a new output root. A completed manifest is published only after every PNG is written.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)
    pending_manifest = OUTPUT_DIR / "manifest.csv.partial"
    with pending_manifest.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        with tqdm(total=args.identities * args.variants, unit="pair", desc="Synthetic glare") as progress:
            number = 0
            for index in range(args.identities):
                while True:
                    number += 1
                    qr_id = f"glare_{number:06d}"
                    if qr_id not in excluded_ids:
                        break
                while True:
                    payload = "GLR-" + "".join(payload_rng.choice(alphabet, size=PAYLOAD_LENGTH - 4))
                    if payload not in used_payloads:
                        used_payloads.add(payload)
                        break

                split = "validation" if index in validation else "train"
                folder = Path(split) / qr_id
                (OUTPUT_DIR / folder).mkdir(parents=True)
                clean_path, mask_path = folder / "clean.png", folder / "finder_mask.png"
                clean, finder = render_targets(payload, args.resolution)
                save_png(OUTPUT_DIR / clean_path, clean)
                save_png(OUTPUT_DIR / mask_path, finder)

                profiles = np.resize(glare_rng.permutation(PROFILES), args.variants)
                glare_rng.shuffle(profiles)
                shadow_indices = set(glare_rng.choice(args.variants, size=shadow_count, replace=False))
                for variant, profile in enumerate(profiles):
                    shadow = variant in shadow_indices
                    distorted, strength, depth = distort(clean, profile, shadow, x, y, glare_rng, config)
                    pair_id = f"{qr_id}_{variant + 1:03d}"
                    distorted_path = folder / f"{pair_id}.png"
                    save_png(OUTPUT_DIR / distorted_path, distorted)
                    writer.writerow({
                        "pair_id": pair_id, "qr_id": qr_id, "split": split, "payload": payload,
                        "artifact_type": "glare+shadow" if shadow else "glare",
                        "glare_profile": profile, "glare_strength": strength, "shadow_depth": depth,
                        "distorted_path": distorted_path.as_posix(), "clean_path": clean_path.as_posix(),
                        "finder_mask_path": mask_path.as_posix(),
                    })
                    progress.update()

    settings = {
        "seed": args.seed, "resolution": args.resolution, "variants_per_identity": args.variants,
        "shadow_variants_per_identity": shadow_count, "qr_version": VERSION, "error_correction": "L",
        "pixels_per_module": args.resolution // GRID_MODULES, "border_modules": BORDER,
        "split_identities": {"train": args.identities - validation_count, "validation": validation_count},
        "manifest_paths_relative_to": "dataset root",
        "exclusion_manifests": [str(path) for path in (CLEAN_MANIFEST, *args.exclude_manifest)],
        "augmentation": asdict(config),
    }
    (OUTPUT_DIR / "generation_config.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    pending_manifest.rename(OUTPUT_DIR / "manifest.csv")
    print(f"Saved {args.identities * args.variants:,} pairs to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
