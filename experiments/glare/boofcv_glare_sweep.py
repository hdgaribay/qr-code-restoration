"""Exploratory classical preprocessing sweep on the BoofCV glare crops."""

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib
import numpy as np

from experiments.glare.otsu_thresholding import MIN_TILE_RANGE, TILE_SIZE, blockwise_otsu, bottom_hat, restore

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap


INPUTS = Path("datasets/boofcv/crops/glare")
SAVED_D = Path("results/glare_results/boofcv/classical/D")
OUTPUT = Path("results/boofcv_glare_preprocessing")


@dataclass(frozen=True)
class Config:
    name: str
    phase: str
    steps: tuple = ()


def configurations(args):
    yield Config("Original", "baseline")
    yield Config("A", "baseline", (("gaussian_threshold", {"window": 31}),))
    yield Config("B", "baseline", (("bottom_hat", {}), ("gaussian_threshold", {"window": 31})))
    yield Config("C", "baseline", (("blockwise_otsu", {}),))
    yield Config("D", "baseline", (("method_d", {}),))
    yield from (Config(f"E pad {n}m", "single", (("pad", {"modules": n}),)) for n in args.padding)
    yield from (Config(f"F bicubic {n}x", "single", (("upscale", {"factor": n}),)) for n in args.scales)
    for clip in args.clips:
        for grid in args.grids:
            yield Config(f"G CLAHE {clip:g}/{grid}", "single", (("clahe", {"clip": clip, "grid": grid}),))
    yield from (Config(f"H gamma {n:g}", "single", (("gamma", {"gamma": n}),)) for n in args.gamma)
    yield from (Config(f"I smooth {n}", "single", (("smooth", {"kernel": n}),)) for n in args.smoothing)
    yield from (Config(f"J adaptive {n:g}m", "single", (("gaussian_threshold", {"modules": n}),))
                for n in args.windows)

    # Small predefined combinations. The D tile stays 48 px on its actual input.
    up = ("upscale", {"factor": args.combo_scale})
    pad = ("pad", {"modules": args.combo_padding})
    d = ("method_d", {})
    yield Config("F + E", "combination", (up, pad))
    yield Config("G + D", "combination", (("clahe", {"clip": 2, "grid": 8}), d))
    yield Config("I + D", "combination", (("smooth", {"kernel": 3}), d))
    yield Config("D + E", "combination", (d, pad))
    yield Config("F + D + E", "combination", (up, d, pad))


def min_gray(image):
    return image.min(axis=2) if image.ndim == 3 else image


def method_d(image):
    return restore(image) if image.ndim == 3 else blockwise_otsu(bottom_hat(image))


def apply(config, image, module_px):
    settings = []
    for step, options in config.steps:
        actual = dict(options)
        if step == "pad":
            width = max(1, round(options["modules"] * module_px))
            actual["border_px"] = width
            image = cv2.copyMakeBorder(image, width, width, width, width, cv2.BORDER_CONSTANT,
                                       value=(255, 255, 255) if image.ndim == 3 else 255)
        elif step == "upscale":
            factor = options["factor"]
            image = cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)
            module_px *= factor
        elif step == "clahe":
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
            grid = options["grid"]
            image = cv2.createCLAHE(clipLimit=options["clip"], tileGridSize=(grid, grid)).apply(gray)
        elif step == "gamma":
            lut = np.rint(255 * (np.arange(256) / 255) ** options["gamma"]).astype(np.uint8)
            image = cv2.LUT(image, lut)
        elif step == "smooth":
            kernel = options["kernel"]
            image = cv2.GaussianBlur(image, (kernel, kernel), sigmaX=0)
        elif step == "gaussian_threshold":
            window = options.get("window")
            if window is None:
                window = max(3, round(options["modules"] * module_px)) | 1
            actual.update(window=window, c=8)
            image = cv2.adaptiveThreshold(min_gray(image), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                          cv2.THRESH_BINARY, window, 8)
        elif step == "bottom_hat":
            actual["kernel_px"] = max(3, round(max(image.shape[:2]) / 7)) | 1
            image = bottom_hat(min_gray(image))
        elif step == "blockwise_otsu":
            actual.update(tile_px=TILE_SIZE, min_tile_range=MIN_TILE_RANGE)
            image = blockwise_otsu(min_gray(image))
        elif step == "method_d":
            actual.update(tile_px=TILE_SIZE, min_tile_range=MIN_TILE_RANGE,
                          kernel_px=max(3, round(max(image.shape[:2]) / 7)) | 1)
            image = method_d(image)
        else:
            raise ValueError(step)
        settings.append({"step": step, **actual})
    return image, settings


def decode(detector, image, expected=None):
    try:
        payload, corners, straight = detector.detectAndDecode(image)
    except (cv2.error, UnicodeDecodeError) as error:
        return "decoder_error", "", None, str(error)
    modules = None
    if straight is not None and straight.ndim == 2 and straight.shape[0] == straight.shape[1]:
        size = straight.shape[0]
        if 21 <= size <= 177 and (size - 21) % 4 == 0:
            modules = size
    if payload:
        status = "decoded" if expected is None or payload == expected else "wrong_payload"
    else:
        status = "not_detected" if corners is None or not corners.size else "detected_no_decode"
    return status, payload, modules, ""


def finder_module_estimate(image, symbol_side, margin, fallback_modules, decoded_modules):
    if decoded_modules is not None:
        return symbol_side / decoded_modules, "original_decode_grid"

    # Estimate pitch from repeated black-white-black-white-black 1:1:3:1:1 runs
    # near the three expected finder locations in the rectified BoofCV crop.
    gray = min_gray(image)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    height, width = gray.shape
    sizes = []
    for y in range(height):
        if not (margin <= y / height <= margin + 0.23 or 1 - margin - 0.23 <= y / height <= 1 - margin):
            continue
        dark = binary[y] == 0
        edges = np.r_[0, np.flatnonzero(dark[1:] != dark[:-1]) + 1, width]
        lengths = np.diff(edges)
        for i in range(1, len(lengths) - 5):
            if not dark[edges[i]]:
                continue
            runs = lengths[i:i + 5]
            pitch = runs.sum() / 7
            if not symbol_side / 85 <= pitch <= symbol_side / 19:
                continue
            if np.any(np.abs(runs - pitch * np.array([1, 1, 3, 1, 1])) > max(1.25, pitch * 0.4)):
                continue
            cx = (edges[i] + edges[i + 5]) / 2
            finder_x = margin * width + 3.5 * pitch
            finder_y = margin * height + 3.5 * pitch
            centers = ((finder_x, finder_y), (width - finder_x, finder_y), (finder_x, height - finder_y))
            if any(abs(cx - x) <= 2 * pitch and abs(y - yy) <= 2.5 * pitch for x, yy in centers):
                sizes.append(pitch)
    if len(sizes) >= 3:
        bins = np.arange(21, 90, 4)
        nearest = bins[np.abs(symbol_side / np.asarray(sizes)[:, None] - bins).argmin(axis=1)]
        values, counts = np.unique(nearest, return_counts=True)
        winner = counts.argmax()
        if counts[winner] >= 3 and counts[winner] >= 0.5 * len(nearest):
            return symbol_side / int(values[winner]), "finder_runs"
    return symbol_side / fallback_modules, "crop_geometry_fallback"


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(config, rows):
    hits = sum(row["success"] for row in rows)
    before = sum(row["original_success"] for row in rows)
    recovered = sum(row["success"] and not row["original_success"] for row in rows)
    lost = sum(row["original_success"] and not row["success"] for row in rows)
    total = len(rows)
    return {
        "configuration": config.name, "phase": config.phase,
        "parameters": json.dumps(config.steps, separators=(",", ":")),
        "crops": total, "nonempty_decodes": sum(bool(row["payload"]) for row in rows),
        "successes": hits, "success_rate_pct": round(100 * hits / total, 3),
        "improvement_pp": round(100 * (hits - before) / total, 3),
        "recovered": recovered, "lost": lost,
        "not_detected": sum(row["status"] == "not_detected" for row in rows),
        "detected_no_decode": sum(row["status"] == "detected_no_decode" for row in rows),
        "decoder_errors": sum(row["status"] == "decoder_error" for row in rows),
        "verified_correct": sum(row["verified_correct"] for row in rows),
        "unverified_decodes": sum(row["success"] and not row["verified_correct"] for row in rows),
        "wrong_payload": sum(row["status"] == "wrong_payload" for row in rows),
        "original_first_successes": before + recovered,
        "original_first_rate_pct": round(100 * (before + recovered) / total, 3),
    }


def make_figures(output, configs, aggregate, rows_by_method, images, modules, max_cases):
    names = [config.name for config in configs]
    files = list(images)
    by_name = {config.name: config for config in configs}
    scores = {row["configuration"]: row for row in aggregate}
    colors = {"baseline": "#6b7280", "single": "#168080", "combination": "#6554a4"}
    fig, ax = plt.subplots(figsize=(10, 0.33 * len(names) + 2), layout="constrained")
    percentages = [scores[name]["success_rate_pct"] for name in names]
    bars = ax.barh(names, percentages, color=[colors[c.phase] for c in configs])
    ax.bar_label(bars, labels=[f"{scores[name]['successes']}/{len(files)}" for name in names], padding=4)
    ax.axvline(percentages[0], linestyle="--", color="#374151", linewidth=1)
    ax.set_xlim(0, min(115, max(percentages) + 13))
    ax.invert_yaxis()
    ax.set(title="BoofCV glare decoding by configuration", xlabel="Success rate (%)")
    fig.savefig(output / "decode_rates.png", dpi=150)
    plt.close(fig)

    matrix = np.array([[rows_by_method[name][filename]["success"] for filename in files] for name in names])
    fig, ax = plt.subplots(figsize=(15, 0.33 * len(names) + 2), layout="constrained")
    ax.imshow(matrix, aspect="auto", interpolation="nearest", cmap=ListedColormap(["#e5e7eb", "#168080"]))
    ax.set_yticks(range(len(names)), names)
    ax.set_xticks(range(len(files)), [Path(name).stem.removeprefix("image").replace("_qr", "/")
                                    for name in files], rotation=90, fontsize=8)
    ax.set(title="Decode outcomes by crop (teal = success)", xlabel="Image / crop index")
    fig.savefig(output / "decode_heatmap.png", dpi=150)
    plt.close(fig)

    new = sorted((name for name in names if by_name[name].phase != "baseline"),
                 key=lambda name: (-scores[name]["successes"], -scores[name]["recovered"], name))
    finalists = list(dict.fromkeys([new[0], max(new, key=lambda name: scores[name]["original_first_successes"])]))
    if len(finalists) < 2:
        finalists.append(new[1])

    def gallery(filename, title, cases, methods):
        if not cases:
            return
        fig, axes = plt.subplots(len(cases), len(methods), squeeze=False,
                                 figsize=(3.1 * len(methods), 2.9 * len(cases)), layout="constrained")
        fig.suptitle(title)
        for row, crop in enumerate(cases):
            for col, name in enumerate(methods):
                ax = axes[row, col]
                pixels, _ = apply(by_name[name], images[crop], modules[crop][0])
                display = cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB) if pixels.ndim == 3 else pixels
                status = rows_by_method[name][crop]["status"].replace("_", " ")
                ax.imshow(display, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
                ax.set_title(f"{Path(crop).stem} · {name}\n{status}", fontsize=9)
                ax.axis("off")
        fig.savefig(output / filename, dpi=150)
        plt.close(fig)

    def standout(metric):
        return next((name for name in new if scores[name][metric]), None)

    gain_method, loss_method = standout("recovered"), standout("lost")
    before = rows_by_method["Original"]
    gains = [f for f in files if gain_method and not before[f]["success"] and rows_by_method[gain_method][f]["success"]]
    losses = [f for f in files if loss_method and before[f]["success"] and not rows_by_method[loss_method][f]["success"]]
    failures = [f for f in files if not any(rows_by_method[name][f]["success"] for name in names)]
    overview = list(dict.fromkeys(gains[:2] + losses[:1] + failures[:1] + files))[:max_cases + 1]
    gallery("comparisons.png", "Original, Method D, and leading new configurations", overview,
            ["Original", "D", *finalists])
    gallery("newly_recovered.png", f"Originally unreadable crops recovered by {gain_method}", gains[:max_cases],
            list(dict.fromkeys(["Original", "D", gain_method, *finalists])))
    gallery("damaged.png", f"Originally readable crops lost after {loss_method}", losses[:max_cases],
            list(dict.fromkeys(["Original", "D", loss_method, *finalists])))
    gallery("consistently_unsuccessful.png", "No successful decode in any tested configuration", failures[:max_cases],
            ["Original", "D", *finalists])
    return {"gallery_finalists": finalists, "gain_example_method": gain_method, "loss_example_method": loss_method,
            "consistently_unsuccessful_count": len(failures)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--expected-payloads", type=Path, help="Optional CSV with image filename and payload columns")
    parser.add_argument("--padding", nargs="+", type=int, default=[2, 4, 8])
    parser.add_argument("--scales", nargs="+", type=int, default=[2, 3, 4])
    parser.add_argument("--clips", nargs="+", type=float, default=[2, 4])
    parser.add_argument("--grids", nargs="+", type=int, default=[4, 8])
    parser.add_argument("--gamma", nargs="+", type=float, default=[0.5, 0.75, 1.5, 2])
    parser.add_argument("--smoothing", nargs="+", type=int, default=[3, 5])
    parser.add_argument("--windows", nargs="+", type=float, default=[3, 5, 7], help="Adaptive window in module widths")
    parser.add_argument("--combo-scale", type=int, default=2)
    parser.add_argument("--combo-padding", type=int, default=4)
    parser.add_argument("--crop-margin", type=float, default=0.10)
    parser.add_argument("--fallback-version", type=int, default=1)
    parser.add_argument("--max-cases", type=int, default=3, help="Maximum crops in each focused gallery")
    args = parser.parse_args()
    positive = (*args.padding, *args.scales, *args.clips, *args.grids, *args.gamma, *args.windows,
                args.combo_scale, args.combo_padding, args.max_cases)
    if not all(np.isfinite(n) and n > 0 for n in positive) or any(n < 3 or n % 2 == 0 for n in args.smoothing):
        parser.error("Use positive finite parameters and odd smoothing kernels at least 3 pixels wide")
    if not 0 <= args.crop_margin < 0.5 or not 1 <= args.fallback_version <= 40:
        parser.error("Invalid crop margin or QR fallback version")
    configs = list(configurations(args))
    if len(configs) != len({config.name for config in configs}):
        parser.error("Parameter lists must not produce duplicate configuration names")

    paths = sorted(INPUTS.glob("*_qr*.png"))
    if len(paths) != 46:
        raise ValueError(f"Expected 46 BoofCV glare crops in {INPUTS}, found {len(paths)}")
    expected = {}
    if args.expected_payloads:
        with args.expected_payloads.open(newline="", encoding="utf-8") as file:
            expected = {Path(row["image"]).name: row["payload"] for row in csv.DictReader(file)}

    detector = cv2.QRCodeDetectorAruco()
    images, modules, original_results = {}, {}, {}
    fallback_modules = 21 + 4 * (args.fallback_version - 1)
    for path in paths:
        image = cv2.imread(str(path))
        saved = cv2.imread(str(SAVED_D / path.name), cv2.IMREAD_UNCHANGED)
        if image is None or saved is None or not np.array_equal(saved, restore(image)):
            raise ValueError(f"Could not verify current Method D against saved baseline for {path.name}")
        images[path.name] = image
        result = decode(detector, image, expected.get(path.name))
        original_results[path.name] = result
        symbol_side = min(image.shape[:2]) * (1 - 2 * args.crop_margin)
        modules[path.name] = finder_module_estimate(image, symbol_side, args.crop_margin, fallback_modules, result[2])

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=False)
    aggregate, per_image, rows_by_method = [], [], {}
    for config in configs:
        rows = []
        for filename, image in images.items():
            pitch, estimate_source = modules[filename]
            pixels, actual = apply(config, image, pitch)
            before, original_payload, *_ = original_results[filename]
            truth = expected.get(filename)
            status, payload, _, error = (original_results[filename] if not config.steps else
                                         decode(detector, pixels, truth))
            rows.append({
                "configuration": config.name, "phase": config.phase, "image": filename,
                "status": status, "payload": payload, "expected_payload": truth or "",
                "success": int(status == "decoded"), "verified_correct": int(bool(truth) and status == "decoded"),
                "original_status": before, "original_payload": original_payload,
                "original_success": int(before == "decoded"),
                "matches_original_payload": int(payload == original_payload) if payload and original_payload else "",
                "estimated_module_px": round(pitch, 4), "module_estimate_source": estimate_source,
                "actual_parameters": json.dumps(actual, separators=(",", ":")), "decoder_error": error,
            })
        summary = summarize(config, rows)
        aggregate.append(summary)
        per_image.extend(rows)
        rows_by_method[config.name] = {row["image"]: row for row in rows}
        print(f"{config.name:22} {summary['successes']:2}/{len(paths)}  +{summary['recovered']} "
              f"-{summary['lost']}  original-first {summary['original_first_successes']:2}/{len(paths)}", flush=True)

    write_csv(output / "aggregate.csv", aggregate)
    write_csv(output / "per_image.csv", per_image)
    figures = make_figures(output, configs, aggregate, rows_by_method, images, modules, args.max_cases)
    run = {
        "inputs": str(INPUTS), "saved_d_reference": str(SAVED_D), "opencv": cv2.__version__,
        "numpy": np.__version__, "detector": "QRCodeDetectorAruco.detectAndDecode",
        "success_criterion": "Exact match when known; otherwise nonempty payload", "parameters": vars(args),
        "module_estimate": "Decoded grid, then finder run lengths, then explicit crop geometry and fallback QR version",
        "gamma_formula": "output = input ** gamma on [0, 1]", **figures,
    }
    (output / "run.json").write_text(json.dumps(run, indent=2, default=str) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
