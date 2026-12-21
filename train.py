import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent / "src"))

from platedet import MODELS, frcnn


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a license plate detector.")
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--epochs", type=int, default=None, help="Overrides the epoch count in config.yaml")
    parser.add_argument("--fraction", type=float, default=1.0, help="Fraction of the training set to use")
    parser.add_argument("--device", default=None, help="Overrides training.device in config.yaml, e.g. cuda:0")
    args = parser.parse_args()

    root = Path(__file__).parent
    config = yaml.safe_load((root / "config.yaml").read_text())
    train_cfg = config["training"]
    model_cfg = config["models"][args.model]

    epochs = args.epochs or train_cfg["epochs"]
    batch = model_cfg.get("batch", train_cfg["batch"])
    device = args.device or train_cfg["device"]
    runs_dir = root / "runs"

    if args.model == "fasterrcnn":
        best = frcnn.train(
            raw_dir=root / config["data"]["raw_dir"],
            out_dir=runs_dir / "fasterrcnn",
            imgsz=train_cfg["imgsz"],
            epochs=epochs,
            batch=batch,
            lr=model_cfg["lr"],
            momentum=model_cfg["momentum"],
            weight_decay=model_cfg["weight_decay"],
            device=device,
            workers=train_cfg["workers"],
            seed=train_cfg["seed"],
            fraction=args.fraction,
        )
        print(f"best weights: {best}")
        return

    from ultralytics import RTDETR, YOLO

    cls = RTDETR if args.model == "rtdetr" else YOLO
    model = cls(model_cfg["weights"])
    model.train(
        data=str(root / config["data"]["yolo_dir"] / "data.yaml"),
        epochs=epochs,
        imgsz=train_cfg["imgsz"],
        batch=batch,
        device=device,
        workers=train_cfg["workers"],
        seed=train_cfg["seed"],
        fraction=args.fraction,
        project=str(runs_dir),
        name=args.model,
        exist_ok=True,
        plots=True,
    )


if __name__ == "__main__":
    main()
