import json
import argparse
from pathlib import Path

OUT_DIR = Path("datasets/boofcv/generated/raw")
CATEGORIES = {"glare", "shadows", "blurred"}

# Uses the local cache from your earlier run, so nothing is re-downloaded.
def main():
    from datasets import load_dataset

    parser = argparse.ArgumentParser(description="Fetch BoofCV test-split assets")
    parser.add_argument("--raw-root", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    ds = load_dataset("devmandan/boofcv-qr-images-v2", split="test")
    ds = ds.filter(lambda r: r["category"] in CATEGORIES)

    corners = {c: {} for c in CATEGORIES}
    for row in ds:
        name = Path(row["source_path"]).stem + ".png"   # same name as the saved image
        corners[row["category"]][name] = row["corners"]  # list of 4-point quads, one per QR

    for category, data in corners.items():
        out = args.raw_root / category / "corners.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(data, indent=1))
        print(f"Saved: {out} ({len(data)} images)")


if __name__ == "__main__":
    main()
