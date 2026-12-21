<h1 align="center">One-Stage, Two-Stage, or Transformer?<br>A Comparative Study of License Plate Detection with Downstream OCR</h1>

<p align="center">
  Amine Sadik<br>
  Oregon State University<br>
  Corvallis, OR, USA
</p>

A comparison of three object detectors, one from each major family, on license plate detection. Each detector feeds the same EasyOCR recognizer, so the comparison covers what a detector does to the final plate reading and not only its box metrics. The models are YOLOv8n (one-stage), Faster R-CNN with a MobileNetV3-Large-FPN backbone (two-stage), and RT-DETR-L (transformer).

[Read the technical report (PDF)](<assets/report.pdf>)

<p align="center">
  <img src="assets/demo.gif" alt="Each detector's plate boxes and OCR readings shown side by side on test images" width="480">
</p>

Each panel shows one detector's predicted boxes on the same test image, with the text that EasyOCR read from each box.

## Pipeline

<p align="center">
  <img src="assets/workflow.png" alt="Pipeline from detector boxes through cropping and preprocessing to EasyOCR" width="580">
</p>

The detector is the **only** stage that changes between experiments. Each predicted box is padded by 5% per side and cropped. The crop is converted to grayscale and upscaled with bicubic interpolation to a height of 128 px, then read by EasyOCR (CRAFT + CRNN). When a plate yields several text fragments, such as the two rows of a motorcycle plate, the fragments are grouped into lines, ordered left to right within each line, and joined top to bottom across lines.

| Family | Model | Source |
| --- | --- | --- |
| One-stage | YOLOv8n | Ultralytics |
| Two-stage | Faster R-CNN, MobileNetV3-Large-FPN | torchvision |
| Transformer | RT-DETR-L | Ultralytics |

## Key results

All models were trained for 10 epochs at 512 px on an Apple M4 (MPS backend), starting from COCO-pretrained weights. The test split has 882 images and 902 plates.

| Model | Params | mAP50 | mAP50-95 | mAP (small) | F1 | Latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLOv8n | 3.1M | 0.977 | 0.678 | 0.533 | **0.976** | **15.6 ms** |
| Faster R-CNN | 19.0M | 0.957 | 0.638 | 0.406 | 0.950 | 25.4 ms |
| RT-DETR-L | 32.8M | **0.981** | **0.701** | **0.571** | 0.964 | 54.2 ms |

RT-DETR-L draws the tightest boxes and does best on small plates. YOLOv8n comes within 0.023 mAP of it while running 3.5× faster, training about 13× faster, and using a tenth of the parameters. Faster R-CNN trails both in accuracy and speed; its one strength is large plates.

End-to-end reading tells a different story. CER and exact match below are measured on 56 hand-labelled plates.

| Boxes from | Crops | Read rate | CER | Exact match |
| --- | ---: | ---: | ---: | ---: |
| Ground-truth boxes | 902 | 0.925 | 0.178 | 0.268 |
| YOLOv8n | 906 | 0.925 | **0.167** | **0.339** |
| Faster R-CNN | 913 | 0.918 | 0.189 | 0.304 |
| RT-DETR-L | 940 | 0.887 | 0.187 | 0.268 |

The detector ranking does **not** carry over. All CER values fall within the sampling noise, and even ground-truth boxes give only 27% exact reads, so the off-the-shelf recognizer is the bottleneck. 17 of the 41 misreads come from one systematic error, in which the province code "51" is read as "6…". Format-aware decoding would likely improve results more cheaply than a stronger detector.

<p align="center">
  <img src="assets/figures/speed_accuracy.png" alt="Detection accuracy against latency for the three detectors" width="380">
  <img src="assets/figures/pr_curves.png" alt="Precision-recall curves for the three detectors" width="380">
</p>
<p align="center">
  <img src="assets/figures/training_curves.png" alt="Training loss and validation mAP per epoch" width="380">
  <img src="assets/figures/ocr.png" alt="OCR read rate, CER and exact match by box source" width="380">
</p>

## Evaluation metrics

Let $B_p$ be a predicted box and $B_g$ a ground-truth box. Their overlap is

$$
\mathrm{IoU}(B_p,B_g)=\frac{\lvert B_p\cap B_g\rvert}{\lvert B_p\cup B_g\rvert}.
$$

Predictions at confidence $\ge 0.001$ are written in COCO format and scored with `pycocotools`, which gives mAP50, mAP50-95, mAP75, and AP by object size. Precision, recall, and F1 use greedy matching at confidence $0.25$ and $\mathrm{IoU}\ge 0.5$. Latency is the median single-image time at batch size 1, including pre- and post-processing, over 200 test images after 10 warm-up runs.

For OCR, let $\hat y$ be the predicted string and $y$ the reference, both reduced to alphanumeric characters. The character error rate uses the Levenshtein distance $d_L$:

$$
\mathrm{CER}=\min\!\left(1,\ \frac{d_L(\hat y,y)}{\lvert y\rvert}\right).
$$

A crop counts as *read* when $\lvert\hat y\rvert\ge 4$. Exact match is measured against `results/plate_labels.csv`, which holds 56 hand-transcribed test plates. A plate that the detector misses at $\mathrm{IoU}\ge 0.5$ counts as an empty read, so a missed detection always costs the full CER of 1.

## Reading the results

Each script writes to `results/`. Everything there except `plate_labels.csv` is generated and git-ignored, as are `data/`, `datasets/`, `runs/`, and model weights (`*.pt`).

| File | Contents |
| --- | --- |
| `detection.csv` | One row per model with the detection metrics, parameter count, and latency |
| `pr_curves.json` | Precision–recall points per model, used for the PR figure |
| `preds_<model>.json` | COCO-format test predictions for one detector |
| `ocr.csv` | Read rate, CER, and exact match per box source |
| `ocr_<source>.csv` | One row per crop with the image, box, detector score, reading, OCR confidence, and OCR time |
| `ocr_ablation.csv` | OCR scores for each preprocessing setting in the sweep |

## Usage

From the repository root, use Python **3.11.9**, the version specified in `pyproject.toml`. On macOS or Linux, create an environment and install the dependencies:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Download the dataset, train each detector, then evaluate and read the plates:

```bash
python prepare_data.py
python train.py --model yolov8
python train.py --model fasterrcnn
python train.py --model rtdetr
python evaluate.py
python ocr.py
python visualize.py --frames 16 --seed 3
```

`prepare_data.py` downloads the data into `data/raw` and converts it to YOLO format in `data/yolo`. Trained weights go to `runs/<model>/`. `evaluate.py` skips any model whose weights it cannot find, and `visualize.py` skips the OCR figures and the GIF if `ocr.py` has not been run. To sweep OCR preprocessing settings on the hand-labelled crops, run `python ocr_ablation.py`.

| Script | CLI option | Default | Meaning |
| --- | --- | ---: | --- |
| `train.py` | `--model` | Required | Detector to train: `yolov8`, `fasterrcnn`, or `rtdetr` |
| `train.py` | `--epochs` | From config | Number of training epochs |
| `train.py` | `--fraction` | 1.0 | Fraction of the training set to use |
| `train.py`, `evaluate.py` | `--device` | From config | Device override, for example `cuda:0` or `cpu` |
| `evaluate.py`, `ocr.py` | `--models` | All three | Detectors to evaluate |
| `evaluate.py`, `ocr.py` | `--split` | `test` | Dataset split to evaluate on |
| `ocr.py` | `--gpu` | Off | Let EasyOCR use the GPU |
| `visualize.py` | `--frames` | 16 | Number of test images in the demo GIF |
| `visualize.py` | `--seed` | 3 | Random seed for choosing the GIF frames |

Edit `config.yaml` to change the data source, training settings, per-model settings, evaluation thresholds, or OCR preprocessing. It sets `training.device: mps` for Apple Silicon; change that value or pass `--device` to run elsewhere.

## Dataset

The data is the [Roboflow license plate object detection dataset](https://huggingface.co/datasets/keremberke/license-plate-object-detection) on Hugging Face. About 95% of the images show Vietnamese car and motorcycle plates. Several of the sources are frame sequences, so near-duplicate images exist.

The images are not stored in this repository: the training split alone is larger than GitHub's 100 MB file limit. `prepare_data.py` downloads them from Hugging Face on the first run and skips any split already in `data/raw`.

| Split | Images | Plates |
| --- | ---: | ---: |
| Train | 6,176 | 6,413 |
| Validation | 1,765 | 1,840 |
| Test | 882 | 902 |

## Limitations

Each model was trained once, with one seed and a fixed 10-epoch budget, and none had fully converged. The models differ in size by about 10× because each is the variant typically deployed for its family rather than a size-matched counterpart. Latencies were measured with PyTorch on MPS without an optimized runtime, so they will differ on other hardware. The OCR subset has only 56 plates, so CER differences below about 0.03 are not resolved.
