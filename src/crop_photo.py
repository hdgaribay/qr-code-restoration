"""
Crops the 20 QR codes out of ONE photo of the printed sheet and saves them
in a folder named after the artifact type (glare, shadow, defocus).

How to use: edit PHOTO and LABEL below, then run   python crop_photo.py

Output:  images/cropped_photos/<LABEL>/qr_0001/<photo name>.png   (one folder per QR code)
"""
from pathlib import Path

import cv2
import numpy as np

# ======================== EDIT THESE EACH RUN ========================
PHOTO = Path("images") / "photographs" / "glare_test.png"   # photo of the printed sheet
LABEL = "G"      # G = glare, S = shadow, D = defocus. Combine: GS, GD, SD, GSD
# =====================================================================

OUT_DIR = Path("images") / "cropped_photos"
VALID_LABELS = ["G", "S", "D", "GS", "GD", "SD", "GSD"]
SCALE = 2        # output size multiplier (2 keeps more detail from big phone photos)
PADDING = 20      # extra white border to keep around each QR, in sheet pixels (0 = tight)

# ---- The printed sheet (pixel positions in qr_codes_to_print.png) ----
# Only change these if you redesign the sheet.
SHEET_W, SHEET_H = 1545, 1999
MARKER_SIZE = 130
MARKER_TOP_LEFT = {0: (24, 59), 1: (1390, 59), 2: (24, 1810), 3: (1390, 1810)}  # id: (x, y)
COLS, ROWS = 4, 5            # QR codes are numbered in reading order: 1 top-left, 2 to its right...
QR_X0, QR_Y0 = 169, 234      # top-left corner of QR number 1
QR_PITCH = 324.25            # distance from one QR to the next
QR_SIZE = 235

# ---------------------------------------------------------------------
if LABEL not in VALID_LABELS:
    raise SystemExit(f"LABEL must be one of {VALID_LABELS}, but it is '{LABEL}'")

img = cv2.imread(str(PHOTO))
if img is None:
    raise SystemExit(f"Could not read the photo: {PHOTO.resolve()}")

# 1. Find the ArUco markers in the photo (ignoring anything that isn't id 0-3).
# 1. Find ArUco markers using multiple preprocessing methods.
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
preview = flat.copy()

# 4. Cut out each QR code and save it.
for k in range(COLS * ROWS):
    row, col = divmod(k, COLS)
    x = round((QR_X0 + col * QR_PITCH - PADDING) * SCALE)
    y = round((QR_Y0 + row * QR_PITCH - PADDING) * SCALE)
    size = round((QR_SIZE + 2 * PADDING) * SCALE)
    qr_id = f"qr_{k + 1:04d}"

    out = OUT_DIR / LABEL / qr_id / f"{PHOTO.stem}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), flat[y:y + size, x:x + size])

    cv2.rectangle(preview, (x, y), (x + size, y + size), (0, 0, 255), 6)
    cv2.putText(preview, str(k + 1), (x + 10, y + 70), cv2.FONT_HERSHEY_SIMPLEX,
                2.5, (0, 0, 255), 6)

# # 5. Save a small preview so you can check the boxes sit on the QR codes.
# preview_path = OUT_DIR / "_preview" / f"{LABEL}_{PHOTO.stem}.png"
# preview_path.parent.mkdir(parents=True, exist_ok=True)
# cv2.imwrite(str(preview_path), cv2.resize(preview, None, fx=0.3, fy=0.3, interpolation=cv2.INTER_AREA))

print(f"Markers used: {sorted(found)}")
print(f"Saved {COLS * ROWS} crops to {OUT_DIR / LABEL}/qr_0001 ... qr_{COLS * ROWS:04d}")
# print(f"Check the alignment in: {preview_path}")