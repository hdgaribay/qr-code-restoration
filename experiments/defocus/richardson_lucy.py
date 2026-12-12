"""Run the original Richardson–Lucy development baseline."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.restoration import richardson_lucy

from experiments.scripts.synthetic.defocus.defocus import disk_psf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results/reproductions/rl_development"))
    args = parser.parse_args()
    input_dir = Path("datasets/synthetic/development/blurred")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    iterations = [5, 10, 20, 40]
    image_paths = sorted(input_dir.glob("qr_*/r*/qr_*_blur_r*.png"))

    print("Searching in:", input_dir.resolve())
    print("Images found:", len(image_paths))
    for num_iterations in iterations:
        for image_path in image_paths:
            # Example: qr_0001_blur_r9.png -> radius 9
            radius = int(image_path.stem.rsplit("_r", 1)[1])
            qr_id = image_path.stem.split("_blur_r", 1)[0]
            output_dir = (
                args.output_dir / f"iter_{num_iterations}"
                / qr_id / f"r{radius}"
            )
            output_dir.mkdir(parents=True, exist_ok=True)

            blurred = np.asarray(
                Image.open(image_path).convert("L"),
                dtype=np.float64
            ) / 255.0

            psf = disk_psf(radius)

            # Add white padding to reduce artificial image-border effects.
            padding = 2 * radius
            padded = np.pad(
                blurred,
                pad_width=padding,
                mode="constant",
                constant_values=1.0
            )

            restored_padded = richardson_lucy(
                padded,
                psf,
                num_iter=num_iterations,
                clip=False
            )

            # Remove the added padding.
            restored = restored_padded[
                padding:-padding,
                padding:-padding
            ]

            restored_uint8 = (
                np.clip(restored, 0.0, 1.0) * 255
            ).round().astype(np.uint8)

            output_path = output_dir / f"{image_path.stem}_rl.png"
            Image.fromarray(restored_uint8).save(output_path)

            print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
