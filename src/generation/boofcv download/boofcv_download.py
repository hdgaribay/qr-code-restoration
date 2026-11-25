from pathlib import Path

from datasets import load_dataset

OUT_DIR = Path("images") / "boofcv"
CATEGORIES = {"glare", "shadows", "blurred"}

ds = load_dataset("devmandan/boofcv-qr-images-v2", split="test")
ds = ds.filter(lambda r: r["category"] in CATEGORIES)
print(f"Downloading {len(ds)} images")

for row in ds:
    out_path = OUT_DIR / row["category"] / (Path(row["source_path"]).stem + ".png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    row["image"].convert("RGB").save(out_path)
    print(f"Saved: {out_path}")