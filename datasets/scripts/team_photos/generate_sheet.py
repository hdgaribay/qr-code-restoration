"""Render a printable sheet from the recorded team QR references and layout."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from .sheet_layout import COLS, MARKER_SIZE, MARKER_TOP_LEFT, QR_PITCH, QR_SIZE, QR_X0, QR_Y0, ROWS, SHEET_H, SHEET_W


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, default=Path("datasets/team_photos/references"))
    parser.add_argument("--output", type=Path, default=Path("datasets/team_photos/generated/qr_sheet.png"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Use a fresh output file: {args.output}")

    canvas = np.full((SHEET_H, SHEET_W), 255, dtype=np.uint8)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_1000)
    for marker, (x, y) in MARKER_TOP_LEFT.items():
        canvas[y:y + MARKER_SIZE, x:x + MARKER_SIZE] = cv2.aruco.generateImageMarker(dictionary, marker, MARKER_SIZE)
    for index in range(ROWS * COLS):
        qr_id = f"qr_{index + 1:04d}"
        path = args.reference_dir / qr_id / f"{qr_id}.png"
        reference = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if reference is None or reference.shape != (290, 290):
            raise ValueError(f"Expected a 290×290 QR reference at {path}")
        row, col = divmod(index, COLS)
        x, y = round(QR_X0 + col * QR_PITCH), round(QR_Y0 + row * QR_PITCH)
        body = cv2.resize(reference[40:250, 40:250], (QR_SIZE, QR_SIZE), interpolation=cv2.INTER_NEAREST)
        canvas[y:y + QR_SIZE, x:x + QR_SIZE] = body
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), canvas):
        raise OSError(f"Could not write {args.output}")
    print(args.output)


if __name__ == "__main__":
    main()
