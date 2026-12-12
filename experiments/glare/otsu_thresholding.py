"""Restore BoofCV glare crops with bottom-hat and block-wise Otsu thresholding."""

import argparse
from pathlib import Path

import cv2
import numpy as np


INPUT_DIR = Path("datasets/boofcv/crops/glare")
OUTPUT_DIR = Path("results/reproductions/boofcv_method_d")
TILE_SIZE = 48
MIN_TILE_RANGE = 8


def bottom_hat(gray):
    size = max(3, round(max(gray.shape) / 7))
    if size % 2 == 0:
        size += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    return 255 - blackhat


def blockwise_otsu(gray):
    otsu_mode = cv2.THRESH_BINARY | cv2.THRESH_OTSU
    global_threshold, _ = cv2.threshold(gray, 0, 255, otsu_mode)
    binary = np.empty_like(gray)
    height, width = gray.shape
    for y in range(0, height, TILE_SIZE):
        for x in range(0, width, TILE_SIZE):
            region = np.s_[y:y + TILE_SIZE, x:x + TILE_SIZE]
            tile = gray[region]
            if int(tile.max()) - int(tile.min()) < MIN_TILE_RANGE:
                _, thresholded = cv2.threshold(
                    tile, global_threshold, 255, cv2.THRESH_BINARY
                )
            else:
                _, thresholded = cv2.threshold(tile, 0, 255, otsu_mode)
            binary[region] = thresholded
    return binary


def restore(img):
    gray = img.min(axis=2)
    return blockwise_otsu(bottom_hat(gray))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--limit", type=int, help="Process only the first N sorted inputs")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    if args.input_dir.resolve() == args.output_dir.resolve():
        parser.error("Choose a separate output directory to preserve the inputs")
    paths = sorted(args.input_dir.glob("*_qr*.png"))[:args.limit]
    if not paths:
        raise FileNotFoundError(f"No BoofCV glare crops found in {args.input_dir.resolve()}")

    args.output_dir.mkdir(parents=True, exist_ok=False)

    decoder = cv2.QRCodeDetector()
    decodes = 0
    readable = 0
    for path in paths:
        img = cv2.imread(str(path))
        if img is None:
            print(f"Could not read {path}")
            continue
        readable += 1

        binary = restore(img)
        out_path = args.output_dir / path.name
        if not cv2.imwrite(str(out_path), binary):
            raise OSError(f"Could not write {out_path}")
        try:
            payload, _, _ = decoder.detectAndDecode(binary)
        except UnicodeDecodeError:
            print(f"{path.name}: decoder returned a non-UTF-8 payload")
            continue
        decodes += bool(payload)

    if not readable:
        raise ValueError("None of the selected BoofCV glare crops were readable")

    print(f"Readable BoofCV glare crops: {readable}/{len(paths)}")
    print("Nonempty decodes / readable crops (no BoofCV expected payloads in repo)")
    print(f"D: {decodes}/{readable} ({100 * decodes / readable:.1f}%)")


if __name__ == "__main__":
    main()
