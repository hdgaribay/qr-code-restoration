import json
from pathlib import Path

import cv2
import numpy as np

IN_DIR = Path("images") / "boofcv"
OUT_DIR = Path("images") / "boofcv_cropped"
CATEGORIES = ["glare", "shadows", "blurred"]

# --- Tunables ---
SIZE = 256      # output crop size (match the U-Net's input size)
MARGIN = 0.10   # fraction of the crop kept as border around the QR (real quiet zone
                # from the photo). Set to 0 for a tight crop on the QR itself.


def crop_qr(img, quad):
    pts = np.array(quad, dtype=np.float32)

    # Warp at roughly the QR's native resolution first, then resize with
    # INTER_AREA so big photos don't alias when shrunk to SIZE.
    side = np.mean([np.linalg.norm(pts[i] - pts[(i + 1) % 4]) for i in range(4)])
    total = max(16, int(round(side / (1 - 2 * MARGIN))))
    lo, hi = MARGIN * total, (1 - MARGIN) * total - 1
    dst = np.array([[lo, lo], [hi, lo], [hi, hi], [lo, hi]], dtype=np.float32)

    M = cv2.getPerspectiveTransform(pts, dst)
    crop = cv2.warpPerspective(img, M, (total, total), borderMode=cv2.BORDER_REPLICATE)

    interp = cv2.INTER_AREA if total > SIZE else cv2.INTER_CUBIC
    return cv2.resize(crop, (SIZE, SIZE), interpolation=interp)


count = 0
for category in CATEGORIES:
    corners_path = IN_DIR / category / "corners.json"
    if not corners_path.exists():
        print(f"Missing {corners_path}, run save_corners.py first")
        continue
    corners = json.loads(corners_path.read_text())

    for name, quads in corners.items():
        img = cv2.imread(str(IN_DIR / category / name))
        if img is None:
            print(f"Could not read {IN_DIR / category / name}")
            continue

        for i, quad in enumerate(quads):
            out = OUT_DIR / category / f"{Path(name).stem}_qr{i}.png"
            out.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out), crop_qr(img, quad))
            count += 1

print(f"Saved {count} crops under {OUT_DIR.resolve()}")
