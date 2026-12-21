import itertools
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).parent / "src"))

from platedet.ocr import PlateReader, crop_box, alnum, cer


def main() -> None:
    root = Path(__file__).parent
    config = yaml.safe_load((root / "config.yaml").read_text())
    labels = pd.read_csv(root / "results" / "plate_labels.csv", dtype={"text": str})
    image_dir = root / config["data"]["raw_dir"] / "test"

    crops = []
    for _, lab in labels.iterrows():
        image = cv2.imread(str(image_dir / lab.file_name))
        crops.append(crop_box(image, np.array([lab.x1, lab.y1, lab.x2, lab.y2], dtype=float)))

    reader = PlateReader(config["ocr"]["languages"])
    rows = []
    for height, clahe, pad, gray in itertools.product([64, 96, 128], [True, False], [0, 12], [True, False]):
        reader.upscale_height, reader.clahe, reader.pad, reader.gray = height, clahe, pad, gray
        texts = [reader.read(c)[0] for c in crops]
        errors = [min(cer(t, truth), 1.0) for t, truth in zip(texts, labels.text)]
        exact = [alnum(t) == alnum(truth) for t, truth in zip(texts, labels.text)]
        rows.append({"upscale_height": height, "clahe": clahe, "pad": pad, "gray": gray,
                     "cer": np.mean(errors), "exact_match": np.mean(exact)})
        print(rows[-1])

    df = pd.DataFrame(rows).sort_values("cer")
    df.to_csv(root / "results" / "ocr_ablation.csv", index=False, float_format="%.4f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
