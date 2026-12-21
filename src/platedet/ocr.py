import re

import cv2
import numpy as np

ALLOWED = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-. "


class PlateReader:
    def __init__(self, languages: list[str], upscale_height: int = 128, clahe: bool = False,
                 pad: int = 0, gray: bool = True, gpu: bool = False):
        import easyocr
        self.reader = easyocr.Reader(languages, gpu=gpu, verbose=False)
        self.upscale_height = upscale_height
        self.clahe = clahe
        self.pad = pad
        self.gray = gray

    def preprocess(self, crop: np.ndarray) -> np.ndarray:
        img = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if self.gray or self.clahe else crop
        h, w = img.shape[:2]
        if h < self.upscale_height:
            scale = self.upscale_height / h
            img = cv2.resize(img, (int(w * scale), self.upscale_height), interpolation=cv2.INTER_CUBIC)
        if self.clahe:
            img = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(img)
        if self.pad:
            img = cv2.copyMakeBorder(img, self.pad, self.pad, self.pad, self.pad, cv2.BORDER_REPLICATE)
        return img

    def read(self, crop: np.ndarray) -> tuple[str, float]:
        if crop.size == 0 or min(crop.shape[:2]) < 4:
            return "", 0.0

        out = self.reader.readtext(self.preprocess(crop), allowlist=ALLOWED, detail=1, paragraph=False)
        if not out:
            return "", 0.0

        text = " ".join(" ".join(r[1] for r in line) for line in group_lines(out))
        conf = float(np.mean([r[2] for r in out]))
        return clean(text), conf


def group_lines(results: list) -> list[list]:
    lines = []
    for r in sorted(results, key=lambda r: np.mean([p[1] for p in r[0]])):
        ys = [p[1] for p in r[0]]
        top, bot = min(ys), max(ys)
        for line in lines:
            overlap = min(bot, line["bot"]) - max(top, line["top"])
            if overlap > 0.5 * min(bot - top, line["bot"] - line["top"]):
                line["items"].append(r)
                line["top"], line["bot"] = min(top, line["top"]), max(bot, line["bot"])
                break
        else:
            lines.append({"top": top, "bot": bot, "items": [r]})
    return [sorted(l["items"], key=lambda r: min(p[0] for p in r[0])) for l in lines]


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", text.upper()).strip()


def alnum(text: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def crop_box(image: np.ndarray, box: np.ndarray, pad: float = 0.05) -> np.ndarray:
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box
    px, py = (x2 - x1) * pad, (y2 - y1) * pad
    x1, y1 = int(max(0, x1 - px)), int(max(0, y1 - py))
    x2, y2 = int(min(w, x2 + px)), int(min(h, y2 + py))
    return image[y1:y2, x1:x2]


def cer(pred: str, truth: str) -> float:
    a, b = alnum(pred), alnum(truth)
    if not b:
        return float(bool(a))
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1] / len(b)
