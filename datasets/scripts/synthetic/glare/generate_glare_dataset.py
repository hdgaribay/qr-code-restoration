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

from experiments.scripts.synthetic.defocus.generate_qr import BORDER, BOX_SIZE, PAYLOAD_LENGTH, VERSION


OUTPUT_DIR = Path("datasets/synthetic/generated/glare")
REALISTIC_OUTPUT_DIR = Path("datasets/synthetic/generated/glare_realistic")
CLEAN_MANIFEST = Path("datasets/team_photos/references/metadata.csv")
PHOTO_DIR = Path("datasets/team_photos/crops")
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


@dataclass(frozen=True)
class RealisticLighting:
    glare_strength: tuple = (0.85, 1.65)
    gradient_amplitude: tuple = (0.14, 0.36)
    shadow_depth: tuple = (0.32, 0.70)
    shadow_feather: tuple = (0.015, 0.065)
    finder_probability: float = 0.65
    partial_probability: float = 0.75
    partial_opacity: tuple = (0.78, 0.94)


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


def lighting_coordinates(resolution):
    coordinates = (np.arange(resolution, dtype=np.float32) + 0.5) / resolution
    return coordinates[None, :], coordinates[:, None]


def finder_edge(resolution, rng):
    """Return a point and an outward normal on one side of a finder ring."""
    module = resolution // GRID_MODULES
    padding = (resolution - GRID_MODULES * module) // 2
    near = (padding + (BORDER + 3.5) * module) / resolution
    far = (padding + (BORDER + SYMBOL_MODULES - 3.5) * module) / resolution
    name, cx, cy = (("top_left", near, near), ("top_right", far, near),
                    ("bottom_left", near, far))[int(rng.integers(3))]
    nx, ny = ((1, 0), (-1, 0), (0, 1), (0, -1))[int(rng.integers(4))]
    offset = rng.uniform(2.6, 3.9) * module / resolution
    return name, cx + nx * offset, cy + ny * offset, nx, ny


def noise_field(shape, grid, rng):
    noise = rng.random((grid, grid), dtype=np.float32)
    return cv2.resize(noise, shape[::-1], interpolation=cv2.INTER_LINEAR)


def distort_realistic(clean, profile, shadow, x, y, rng, config, lighting, force_finder=False):
    """Apply spatially varying illumination and textured specular glare without moving pixels."""
    shape = clean.shape
    angle = rng.uniform(0, 2 * np.pi)
    gradient = (x - 0.5) * np.cos(angle) + (y - 0.5) * np.sin(angle)
    illumination = 0.84 + rng.uniform(*lighting.gradient_amplitude) * gradient
    illumination = illumination + 0.20 * (noise_field(shape, 4, rng) - 0.5)
    white = rng.uniform(*config.white_level)
    ink = rng.uniform(*config.black_level)
    surface = np.clip(np.where(clean > 0, white, ink) * illumination, 0, 1)

    finder = ""
    if force_finder or rng.random() < lighting.finder_probability:
        finder, cx, cy, nx, ny = finder_edge(shape[0], rng)
        dx, dy = x - cx, y - cy
        normal = nx * dx + ny * dy
        tangent = -ny * dx + nx * dy
        # A narrow highlight crosses a ring edge while leaving much of the finder exposed.
        length, width = rng.uniform(0.055, 0.13), rng.uniform(0.014, 0.037)
        slant = rng.uniform(-0.35, 0.35)
        mask = np.exp(-0.5 * ((tangent / length) ** 2 + ((normal - slant * tangent) / width) ** 2))
        profile = "finder_streak"
    else:
        cx, cy = rng.uniform(0.25, 0.75, size=2)
        mask = glare_mask(profile, x, y, rng, config)

    depth = 0.0
    if shadow:
        angle = rng.uniform(0, 2 * np.pi)
        edge = (x - cx) * np.cos(angle) + (y - cy) * np.sin(angle)
        edge += 0.07 * (noise_field(shape, 5, rng) - 0.5)
        penumbra = 0.5 + 0.5 * np.tanh(edge / rng.uniform(*lighting.shadow_feather))
        depth = rng.uniform(*lighting.shadow_depth)
        surface *= 1 - depth * penumbra

    # Mix fine reflection grain with coarser mottling inside the highlight envelope.
    texture = 0.58 + 0.42 * noise_field(shape, 18, rng) + 0.23 * noise_field(shape, 88, rng)
    strength = rng.uniform(*lighting.glare_strength)
    opacity = mask * texture * strength
    limit = rng.uniform(*lighting.partial_opacity) if rng.random() < lighting.partial_probability else 1.0
    tint = rng.uniform(0.89, 1.0, size=3).astype(np.float32)
    opacity = np.clip(opacity[:, :, None] * tint, 0, limit)
    lit = 1 - (1 - surface[:, :, None]) * (1 - opacity)
    return np.rint(lit * 255).astype(np.uint8), strength, depth, profile, finder


def save_png(path, pixels):
    if not cv2.imwrite(str(path), pixels):
        raise OSError(f"Could not save {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--identities", type=int, default=1000)
    parser.add_argument("--variants", type=int, default=10, help="Glare images per identity")
    parser.add_argument("--resolution", type=int, default=GRID_MODULES * BOX_SIZE)
    parser.add_argument("--seed", type=int, default=253)
    parser.add_argument("--output-dir", type=Path, help="Override the output directory for this run")
    parser.add_argument("--shadow-fraction", type=float, default=0.2)
    parser.add_argument("--lighting", choices=("original", "realistic"), default="original")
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
    x, y = lighting_coordinates(args.resolution)
    shadow_count = round(args.variants * args.shadow_fraction)
    realistic = args.lighting == "realistic"
    output_dir = args.output_dir or (REALISTIC_OUTPUT_DIR if realistic else OUTPUT_DIR)
    lighting = RealisticLighting()
    fields = (*FIELDS, "targeted_finder") if realistic else FIELDS

    # Reserve a new output root. A completed manifest is published only after every PNG is written.
    output_dir.mkdir(parents=True, exist_ok=False)
    pending_manifest = output_dir / "manifest.csv.partial"
    with pending_manifest.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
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
                (output_dir / folder).mkdir(parents=True)
                clean_path, mask_path = folder / "clean.png", folder / "finder_mask.png"
                clean, finder = render_targets(payload, args.resolution)
                save_png(output_dir / clean_path, clean)
                save_png(output_dir / mask_path, finder)

                profiles = np.resize(glare_rng.permutation(PROFILES), args.variants)
                glare_rng.shuffle(profiles)
                shadow_indices = set(glare_rng.choice(args.variants, size=shadow_count, replace=False))
                for variant, profile in enumerate(profiles):
                    shadow = variant in shadow_indices
                    extra = {}
                    if realistic:
                        distorted, strength, depth, profile, target = distort_realistic(
                            clean, profile, shadow, x, y, glare_rng, config, lighting
                        )
                        extra["targeted_finder"] = target
                    else:
                        distorted, strength, depth = distort(clean, profile, shadow, x, y, glare_rng, config)
                    pair_id = f"{qr_id}_{variant + 1:03d}"
                    distorted_path = folder / f"{pair_id}.png"
                    save_png(output_dir / distorted_path, distorted)
                    writer.writerow({
                        "pair_id": pair_id, "qr_id": qr_id, "split": split, "payload": payload,
                        "artifact_type": "glare+shadow" if shadow else "glare",
                        "glare_profile": profile, "glare_strength": strength, "shadow_depth": depth,
                        "distorted_path": distorted_path.as_posix(), "clean_path": clean_path.as_posix(),
                        "finder_mask_path": mask_path.as_posix(),
                        **extra,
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
    if realistic:
        settings["realistic_lighting"] = asdict(lighting)
    (output_dir / "generation_config.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    pending_manifest.rename(output_dir / "manifest.csv")
    print(f"Saved {args.identities * args.variants:,} pairs to {output_dir}")


if __name__ == "__main__":
    main()
