import argparse
import json
from pathlib import Path

import cv2
import numpy as np

IN_DIR = Path("datasets/boofcv/raw")
OUT_DIR = Path("datasets/boofcv/generated/crops")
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



def main():
    parser = argparse.ArgumentParser(description="Rectify QR crops using saved BoofCV corners")
    parser.add_argument("--raw-root", type=Path, default=IN_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--inventory", type=Path, help="Keep only filenames in a frozen crop tree")
    parser.add_argument("--categories", nargs="+", choices=CATEGORIES, default=CATEGORIES)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error(f"Use a new crop directory: {args.output_dir}")

    for category in args.categories:
        source = args.raw_root / category
        corners = json.loads((source / "corners.json").read_text())
        wanted = None if args.inventory is None else {p.name for p in (args.inventory / category).glob("*_qr*.png")}
        if wanted == set():
            raise FileNotFoundError(f"No frozen crops in {args.inventory / category}")
        written = set()
        for name, quads in corners.items():
            entries = [(f"{Path(name).stem}_qr{i}.png", quad) for i, quad in enumerate(quads)]
            selected = [(filename, quad) for filename, quad in entries if wanted is None or filename in wanted]
            if not selected:
                continue
            image = cv2.imread(str(source / name))
            if image is None:
                raise OSError(f"Could not read {source / name}")
            for filename, quad in selected:
                out = args.output_dir / category / filename
                out.parent.mkdir(parents=True, exist_ok=True)
                if not cv2.imwrite(str(out), crop_qr(image, quad)):
                    raise OSError(f"Could not write {out}")
                written.add(filename)
        if wanted is not None and written != wanted:
            raise ValueError(f"Missing annotations in {category}: {sorted(wanted - written)}")
        print(f"{category}: wrote {len(written)} crops")


if __name__ == "__main__":
    main()
