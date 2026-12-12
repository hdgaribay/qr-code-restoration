import argparse
from pathlib import Path

OUT_DIR = Path("datasets/boofcv/generated/raw")
CATEGORIES = {"glare", "shadows", "blurred"}

def main():
    from datasets import load_dataset

    parser = argparse.ArgumentParser(description="Fetch BoofCV test-split assets")
    parser.add_argument("--raw-root", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    ds = load_dataset("devmandan/boofcv-qr-images-v2", split="test")
    ds = ds.filter(lambda r: r["category"] in CATEGORIES)
    print(f"Downloading {len(ds)} images")

    for row in ds:
        out_path = args.raw_root / row["category"] / (Path(row["source_path"]).stem + ".png")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if not out_path.exists():
            row["image"].convert("RGB").save(out_path)
        print(f"Saved: {out_path}")

if __name__ == "__main__":
    main()
