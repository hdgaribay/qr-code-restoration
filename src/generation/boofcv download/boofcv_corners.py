import json
from pathlib import Path

from datasets import load_dataset

OUT_DIR = Path("images") / "boofcv"
CATEGORIES = {"glare", "shadows", "blurred"}

# Uses the local cache from your earlier run, so nothing is re-downloaded.
ds = load_dataset("devmandan/boofcv-qr-images-v2", split="test")
ds = ds.filter(lambda r: r["category"] in CATEGORIES)

corners = {c: {} for c in CATEGORIES}
for row in ds:
    name = Path(row["source_path"]).stem + ".png"   # same name as the saved image
    corners[row["category"]][name] = row["corners"]  # list of 4-point quads, one per QR

for category, data in corners.items():
    out = OUT_DIR / category / "corners.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=1))
    print(f"Saved: {out} ({len(data)} images)")
