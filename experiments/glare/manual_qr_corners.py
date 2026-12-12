"""Mark real QR symbol corners in a browser and test normalized restoration."""

import argparse
import base64
import json
import shlex
from pathlib import Path

import cv2
import numpy as np
import torch

from experiments.glare.otsu_thresholding import restore as restore_classical
from experiments.glare.evaluate_glare_unet import predict_heads, render_binary, score
from experiments.common.qr_decode import load_expected_payloads
from experiments.glare.glare_data import read_png
from experiments.glare.glare_unet import GlareUNet


MARKER_PAGE = """<!doctype html>
<meta charset="utf-8">
<title>Mark QR corners</title>
<style>
  body { font: 16px system-ui; margin: 1.5rem; }
  canvas { display: block; max-width: 100%; height: auto; cursor: crosshair; }
  textarea { display: block; width: min(100%, 50rem); margin: 0.5rem 0; }
</style>
<h1>Mark QR corners</h1>
<p>Click the outside corners of the QR symbol, excluding the surrounding margin.
Go clockwise from the top left. Estimate the corner if glare hides it.</p>
<canvas aria-label="QR crop for corner marking"></canvas>
<p id="status" aria-live="polite"></p>
<button id="undo" type="button">Undo last point</button>
<label for="command">DataHub command</label>
<textarea id="command" rows="3" readonly></textarea>
<script>
const canvas = document.querySelector('canvas');
const context = canvas.getContext('2d');
const status = document.querySelector('#status');
const command = document.querySelector('#command');
const points = [];
const labels = ['Top left', 'Top right', 'Bottom right', 'Bottom left'];
const image = new Image();
const baseCommand = __COMMAND__;

function refresh() {
  context.drawImage(image, 0, 0);
  const radius = Math.max(4, canvas.width / 100);
  points.forEach(([x, y], i) => {
    context.fillStyle = '#06e5e5';
    context.beginPath();
    context.arc(x, y, radius, 0, 2 * Math.PI);
    context.fill();
    context.font = `${radius * 2.4}px system-ui`;
    context.fillText(String(i + 1), x + radius * 1.5, y);
  });
  status.textContent = points.length === 4
    ? 'Copy the command below into your DataHub terminal.'
    : `Next corner: ${labels[points.length]}`;
  command.value = points.length === 4
    ? `${baseCommand} --corners ${points.flat().join(' ')}` : '';
}

canvas.addEventListener('click', event => {
  if (!image.complete || !image.naturalWidth || points.length === 4) return;
  const rect = canvas.getBoundingClientRect();
  const x = (event.clientX - rect.left) * canvas.width / rect.width;
  const y = (event.clientY - rect.top) * canvas.height / rect.height;
  points.push([Math.min(Math.round(x), canvas.width - 1), Math.min(Math.round(y), canvas.height - 1)]);
  refresh();
});
document.querySelector('#undo').addEventListener('click', () => {
  if (points.length) { points.pop(); refresh(); }
});
image.onload = () => {
  canvas.width = image.naturalWidth;
  canvas.height = image.naturalHeight;
  refresh();
};
image.src = 'data:image/png;base64,__IMAGE__';
</script>
"""


def write_marker_page(image, args, output):
    ok, png = cv2.imencode(".png", image)
    if not ok:
        raise OSError(f"Could not encode {args.crop}")
    command = shlex.join([
        "python", "-m", "experiments.glare.manual_qr_corners", str(args.crop),
        "--checkpoint", str(args.checkpoint), "--output-dir", str(output),
    ])
    # Escape '<' so a file path cannot terminate the HTML script element.
    encoded_command = json.dumps(command).replace("<", "\\u003c")
    page = MARKER_PAGE.replace("__IMAGE__", base64.b64encode(png.tobytes()).decode("ascii"))
    path = output / "mark_corners.html"
    path.write_text(page.replace("__COMMAND__", encoded_command), encoding="utf-8")
    print(f"Open {path} in a browser to mark the corners.")


def run_check(image, corners, args, output):
    points = np.asarray(corners, dtype=np.float32).reshape(4, 2)
    height, width = image.shape[:2]
    if (not np.isfinite(points).all() or np.any(points < 0)
            or np.any(points >= (width, height)) or not cv2.isContourConvex(points)
            or cv2.contourArea(points, oriented=True) <= 1):
        raise ValueError("Use four distinct corners inside the image, ordered TL TR BR BL")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    settings = checkpoint["settings"]
    device = torch.device("cpu")
    model = GlareUNet(settings["base_channels"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    decoder = cv2.QRCodeDetectorAruco()
    expected = load_expected_payloads(Path("datasets/team_photos/references/metadata.csv"))[args.crop.parent.name]

    size = settings["resolution"]
    # The training crop has a 21-module symbol and a four-module quiet zone on each side.
    center = (size - 1) / 2
    half_side = size * (21 / 29) / 2
    lo, hi = center - half_side, center + half_side
    target = np.float32([[lo, lo], [hi, lo], [hi, hi], [lo, hi]])
    matrix = cv2.getPerspectiveTransform(points, target)
    normalized = cv2.warpPerspective(
        image, matrix, (size, size), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255),
    )
    qr, finder = predict_heads(model, normalized, device, settings)
    restored = render_binary(qr, finder, settings["finder_boost"], normalized.shape[:2])
    finder_map = np.rint(255 * (1 - finder[0, 0].float().sigmoid().cpu().numpy())).astype(np.uint8)
    frames = {
        "original": image,
        "method_d": restore_classical(image),
        "normalized_input": normalized,
        "normalized_unet": restored,
    }
    print(f"Checkpoint epoch {checkpoint['epoch']} | Expected payload {expected!r}")
    for name, pixels in frames.items():
        status, payload = score(decoder, pixels, expected)
        print(f"{name:18} {status:14} {payload!r}")
    for name, pixels in {**frames, "finder_probability": finder_map}.items():
        path = output / f"{name}.png"
        if not cv2.imwrite(str(path), pixels):
            raise OSError(f"Could not write {path}")
    (output / "corners.json").write_text(json.dumps(points.tolist()) + "\n", encoding="utf-8")
    print(f"Saved comparison images in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("crop", type=Path, help="Path to an original G or GS crop")
    parser.add_argument("--checkpoint", type=Path, default=Path("results/glare_unet/realistic_bce/best.pt"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--corners", type=float, nargs=8, help="Four x y pairs in TL TR BR BL order")
    args = parser.parse_args()

    image = read_png(args.crop, cv2.IMREAD_COLOR)
    output = args.output_dir or (args.checkpoint.parent / "manual_corners" / args.crop.parent.parent.name
                                 / args.crop.parent.name / args.crop.stem)
    output.mkdir(parents=True, exist_ok=True)
    if args.corners is None:
        write_marker_page(image, args, output)
    else:
        run_check(image, args.corners, args, output)


if __name__ == "__main__":
    main()
