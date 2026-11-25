from pathlib import Path

import cv2
import numpy as np


# input_dir = Path("images") / "glared"
# output_dir = Path("images") / "glare_restored"
input_dir = Path("images") / "boofcv_cropped" / "glare"
output_dir = Path("images") / "glare_results" / "boofcv_glare_restored"

# --- Tunables ---
BLOCK_SIZE = 31   # odd number; neighborhood size. Should be bigger than a few modules.
C = 8             # a pixel is dark if it is this far below its local average


def restore(img):
    gray = img.min(axis=2)  # keep your min-channel idea
    return cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        BLOCK_SIZE, C,
    )

# image_paths = sorted(input_dir.glob("qr_*/*/v*/qr_*_glared_*_v*_s*.png"))
image_paths = sorted(input_dir.glob("*_qr*.png"))

if not image_paths:
    raise FileNotFoundError(f"No glared images found in {input_dir.resolve()}")

print(f"Images found: {len(image_paths)}")

for image_path in image_paths:
    img = cv2.imread(str(image_path))
    if img is None:
        print(f"Could not read {image_path}")
        continue

    restored = restore(img)

    out_path = output_dir / image_path.relative_to(input_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), restored)
    print(f"Saved: {out_path}")