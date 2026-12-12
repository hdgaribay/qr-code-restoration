"""Rectify a printed sheet using ArUco markers and crop its 20 QR codes."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from .sheet_layout import COLS, MARKER_SIZE, MARKER_TOP_LEFT, QR_PITCH, QR_SIZE, QR_X0, QR_Y0, ROWS, SHEET_H, SHEET_W

SCALE = 2
PADDING = 20
LABELS = ("G", "S", "D", "GS", "GD", "SD", "GSD", "DG", "DS", "DSG")


def crop_photo(photo, label, out_dir):
    img = cv2.imread(str(photo))
    if img is None:
        raise SystemExit(f"Could not read the photo: {photo.resolve()}")

    # 1. Search for sheet markers 0–3 under several lighting corrections.
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    detector = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_1000),
        cv2.aruco.DetectorParameters())

    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))

    found = {}

    for processed in [gray, blur, clahe.apply(gray)]:
        corners, ids, _ = detector.detectMarkers(processed)

        if ids is not None:
            for i, c in zip(ids.flatten(), corners):
                if int(i) in MARKER_TOP_LEFT and int(i) not in found:
                    found[int(i)] = c.reshape(4, 2)

        if len(found) == 4:
            break

    if len(found) < 3:
        raise SystemExit(f"Need at least 3 corner markers, but found {sorted(found)}.")


    # 2. Each marker's corners are listed in the marker's own order (top-left, top-right,
    #    bottom-right, bottom-left), so matching them to the sheet also fixes the rotation.
    def sheet_corners(marker_id):
        x, y = MARKER_TOP_LEFT[marker_id]
        s = MARKER_SIZE
        return [[x, y], [x + s, y], [x + s, y + s], [x, y + s]]


    src = np.concatenate([found[i] for i in found]).astype(np.float32)
    dst = np.concatenate([sheet_corners(i) for i in found]).astype(np.float32) * SCALE
    H, _ = cv2.findHomography(src, dst)

    # 3. Flatten the photo so the sheet is upright and looks like qr_codes_to_print.png.
    flat = cv2.warpPerspective(img, H, (SHEET_W * SCALE, SHEET_H * SCALE))

    # 4. Cut out each QR code and save it.
    for k in range(COLS * ROWS):
        row, col = divmod(k, COLS)
        x = round((QR_X0 + col * QR_PITCH - PADDING) * SCALE)
        y = round((QR_Y0 + row * QR_PITCH - PADDING) * SCALE)
        size = round((QR_SIZE + 2 * PADDING) * SCALE)
        qr_id = f"qr_{k + 1:04d}"

        out = out_dir / label / qr_id / f"{photo.stem}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(out), flat[y:y + size, x:x + size]):
            raise OSError(f"Could not write {out}")

    print(f"Markers used: {sorted(found)}")
    print(f"Saved {COLS * ROWS} crops under {out_dir / label}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photo", type=Path, required=True)
    parser.add_argument("--label", choices=LABELS, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("datasets/team_photos/generated/crops"))
    args = parser.parse_args()
    if any((args.output_dir / args.label).glob(f"qr_*/{args.photo.stem}.png")):
        parser.error("Use a fresh output directory for this photo")
    crop_photo(args.photo, args.label, args.output_dir)


if __name__ == "__main__":
    main()
