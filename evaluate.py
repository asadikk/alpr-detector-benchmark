import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).parent / "src"))

from platedet import MODELS, LABELS, Detector, weights_path, run_detector, summarize, precision_recall, latency
from platedet.metrics import save_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained detectors on the test split.")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--split", default="test")
    parser.add_argument("--device", default=None, help="Overrides training.device in config.yaml, e.g. cuda:0")
    args = parser.parse_args()

    root = Path(__file__).parent
    config = yaml.safe_load((root / "config.yaml").read_text())
    eval_cfg = config["evaluation"]
    imgsz = config["training"]["imgsz"]
    device = args.device or config["training"]["device"]
    raw_dir = root / config["data"]["raw_dir"]
    results_dir = root / "results"

    rows, curves = [], {}
    for name in args.models:
        weights = weights_path(root / "runs", name)
        if not weights.exists():
            print(f"skipping {name}, no weights at {weights}")
            continue

        print(f"evaluating {LABELS[name]}")
        detector = Detector(name, weights, imgsz, device)
        gt, preds = run_detector(raw_dir, args.split, detector)
        stats, pr_curve = summarize(gt, preds)
        pr = precision_recall(gt, preds, eval_cfg["conf"], eval_cfg["iou"])

        paths = [raw_dir / args.split / gt.imgs[i]["file_name"] for i in sorted(gt.getImgIds())]
        ms = latency(detector, paths[: eval_cfg["latency_images"]], device)

        rows.append({
            "model": LABELS[name],
            "key": name,
            "params_m": detector.num_params() / 1e6,
            **stats,
            **pr,
            "latency_ms": ms,
            "fps": 1000 / ms,
        })
        curves[name] = pr_curve.tolist()
        save_json(preds, results_dir / f"preds_{name}.json")
        print(f"  mAP50 {stats['map50']:.3f}  mAP50-95 {stats['map']:.3f}  P {pr['precision']:.3f}  R {pr['recall']:.3f}  {ms:.1f} ms")

    df = pd.DataFrame(rows)
    df.to_csv(results_dir / "detection.csv", index=False, float_format="%.4f")
    save_json(curves, results_dir / "pr_curves.json")
    print(df.drop(columns="key").to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
