"""Restore unpaired BoofCV glare crops with the authors' pretrained DocSHRNet."""

import argparse
import importlib.util
from pathlib import Path
import sys

import cv2
import numpy as np
import torch


INPUT_DIR = Path("datasets/boofcv/crops/glare")
OUTPUT_DIR = Path("results/reproductions/boofcv_docshrnet")
CHECKPOINT = Path("checkpoints/docshrnet.pth")
UPSTREAM_DIR = Path("checkpoints/vendor/DocSHRNet")
METHOD_D_DECODES = 14
BOOFCV_CROPS = 46


def import_source(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_backend(upstream, checkpoint, device):
    if all(importlib.util.find_spec(name) is not None for name in ("pyiqa", "torchvision")):
        # infer.py imports the paired dataset and IQA library even for single images.
        sys.path.insert(0, str(upstream.resolve()))
        try:
            helpers = import_source("_official_docshrnet_infer", upstream / "infer.py")
        finally:
            sys.path.pop(0)
        return helpers.load_model(str(checkpoint), device), helpers.infer_image

    # The architecture and state dict are unchanged. Avoid paired-data and IQA dependencies.
    architecture = import_source("_official_docshrnet", upstream / "model" / "docshrnet.py")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)["model_state_dict"]
    model = architecture.DocSHRNet(img_channel=3, width=32)
    model.load_state_dict({key.removeprefix("module."): value for key, value in state.items()})
    return model.to(device).eval(), None


@torch.inference_mode()
def restore_bgr(model, image, path, device, infer_image):
    if infer_image is not None:
        rgb = infer_image(model, str(path), device)
    else:
        rgb_input = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb_input).permute(2, 0, 1).unsqueeze(0).to(device)
        prediction = model(tensor.float().div_(255))
        rgb = prediction[0].clamp(0, 1).mul(255).to(torch.uint8).permute(1, 2, 0).cpu().numpy()

    # Upstream forward pads to a multiple of model.padder_size (16) and crops back.
    if rgb.shape != image.shape or rgb.dtype != np.uint8:
        raise ValueError(f"Unexpected restoration for {path.name}: {rgb.shape}, {rgb.dtype}")
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--input-dir", type=Path, default=INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--upstream-dir", type=Path, default=UPSTREAM_DIR)
    parser.add_argument("--limit", type=int, help="Process only the first N sorted crops")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.input_dir.resolve() == args.output_dir.resolve():
        parser.error("Choose a separate output directory to preserve the input crops")
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint missing: {args.checkpoint}. Download the weights linked in the DocSHRNet README.")
    if not all((args.upstream_dir / name).is_file() for name in ("infer.py", "model/docshrnet.py")):
        parser.error(f"Official DocSHRNet checkout missing: {args.upstream_dir}")
    paths = sorted(args.input_dir.glob("*_qr*.png"))[:args.limit]
    if not paths:
        parser.error(f"No matching crops in {args.input_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    model, infer_image = load_backend(args.upstream_dir, args.checkpoint, device)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    decoder = cv2.QRCodeDetector()
    readable = decodes = 0
    print(f"Device {device} | OpenCV {cv2.__version__} | {len(paths)} selected crops", flush=True)
    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            print(f"{path.name}: unreadable input", flush=True)
            continue
        readable += 1
        restored = restore_bgr(model, image, path, device, infer_image)
        destination = args.output_dir / path.name
        if not cv2.imwrite(str(destination), restored):
            raise OSError(f"Could not write {destination}")
        try:
            payload, _, _ = decoder.detectAndDecode(restored)
        except (cv2.error, UnicodeDecodeError) as error:
            print(f"{path.name}: decoder error ({error})", flush=True)
            continue
        decodes += bool(payload)
        print(f"{path.name}: {'decoded' if payload else 'no decode'}", flush=True)

    if not readable:
        raise ValueError("None of the selected crops were readable")
    print(f"DocSHRNet: {decodes}/{readable} nonempty decodes ({decodes / readable:.1%})")
    if args.input_dir.resolve() == INPUT_DIR.resolve() and readable == BOOFCV_CROPS:
        delta = 100 * (decodes - METHOD_D_DECODES) / BOOFCV_CROPS
        print(f"Method D reference: {METHOD_D_DECODES}/{BOOFCV_CROPS} "
              f"({METHOD_D_DECODES / BOOFCV_CROPS:.1%}); DocSHRNet difference {delta:+.1f} pp")
    print(f"Restored PNGs: {args.output_dir}")


if __name__ == "__main__":
    main()
