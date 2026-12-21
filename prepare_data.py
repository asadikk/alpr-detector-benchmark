import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent / "src"))

from platedet.data import download, coco_to_yolo


def main() -> None:
    root = Path(__file__).parent
    config = yaml.safe_load((root / "config.yaml").read_text())["data"]

    raw_dir = root / config["raw_dir"]
    yolo_dir = root / config["yolo_dir"]

    download(config["repo"], raw_dir, config["splits"])
    yaml_path = coco_to_yolo(raw_dir, yolo_dir, config["splits"])

    for split in config["splits"]:
        n = len(list((yolo_dir / "images" / split).glob("*.jpg")))
        print(f"{split}: {n} images")
    print(f"wrote {yaml_path}")


if __name__ == "__main__":
    main()
