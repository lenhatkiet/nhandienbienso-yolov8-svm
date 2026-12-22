# Vietnamese License Plate Recognition (YOLOv8 + PaddleOCR)

![Plate accuracy](https://img.shields.io/badge/plate%20accuracy-98.5%25-brightgreen)
![Char accuracy](https://img.shields.io/badge/char%20accuracy-99.8%25-brightgreen)

Detects and reads Vietnamese car license plates from parking-gate camera images, served as a REST API in Docker.

This started as a 2024 group project (YOLOv8 + contour segmentation + SVM). The original version read plates poorly:
measured on a hand-labeled test set, it got only **5.5%** of plates fully correct. In 2026 I rebuilt the recognition
stage with PaddleOCR and measured every change on the same test set, raising plate accuracy to **98.5%**.

Original 2024 version (Tkinter UI + SVM): [tag `v2024`](../../tree/v2024).

![demo](docs/demo.jpg)

## Pipeline

```mermaid
flowchart LR
    A[Camera image] --> B[YOLOv8n<br/>plate detection]
    B --> C[Crop plate]
    C --> D[PaddleOCR PP-OCRv6<br/>text detection + recognition]
    D --> E[Normalize<br/>keep A-Z 0-9]
    E --> F["51G39466"]
```

## Results

Test set: 200 images (81 distinct plates) with hand-labeled plate strings. CPU: Intel i5-1135G7.

| Version | Plate accuracy | Character accuracy | Latency / image |
|---|---|---|---|
| 2024: YOLOv8n + contour segmentation + SVM | 5.5% | 66.1% | ~51 ms |
| **2026: YOLOv8n + PaddleOCR** | **98.5%** | **99.8%** | ~558 ms |

- **Detection** (YOLOv8n, 296 validation images): mAP50 = 1.0, mAP50-95 = 0.875, 0 missed plates on the test set.
- **Character accuracy** = 1 − Levenshtein(prediction, truth) / len(truth), summed over all images.
- **Why the 2024 version failed:** contour-based character segmentation breaks on real plates (merged/split characters, dashes, dots), and the SVM confuses look-alike characters such as 0/O.
- **Remaining 3 errors:** 2 plates have the first digit physically covered by an object in the photo; 1 plate crop clips the left edge.
- **Trade-off:** OCR is ~10x slower. The detector is already near-perfect and OCR takes ~90% of the time, so upgrading YOLO was not pursued.

**Limitations:** the test images come from the detector's validation split (also used to select the best checkpoint) and contain only 81 distinct plates from one parking camera setup. Accuracy on other cameras, lighting or motorbike plates has not been measured.

Full numbers: [`results/`](results/). Reproduce the 2024 baseline: `git switch --detach baseline-svm`.

## Quick start (Docker)

```bash
docker build -t lpr-api .
docker run --rm -p 8000:8000 lpr-api
```

```bash
curl -F "file=@car.jpg" http://localhost:8000/predict
# {"plate":"51G39466","found":true,"box":[229,211,322,237],"conf":0.913,"ms":523}
```

- Web UI: http://localhost:8000 (upload a photo, see the detected plate and the OCR crop)
- API docs: http://localhost:8000/docs

![web ui](docs/web-ui.png)

- Non-image upload returns `400 Invalid image file`; no plate found returns `"found": false`.
- Image size: ~4.5 GB (1.0 GB compressed), CPU-only. OCR models are baked into the image, so it runs offline.

## Run locally

Python 3.12:

```bash
python -m venv venv
source venv/Scripts/activate        # Windows Git Bash; Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --port 8000          # API
python evaluate.py --name my_run     # re-run the evaluation on test_set/ → results/my_run_*
```

## Project structure

| Path | Purpose |
|---|---|
| `pipeline.py` | `detect_plate` (YOLOv8) + `read_plate_ocr` (PaddleOCR) |
| `app.py` | FastAPI `/predict` endpoint |
| `evaluate.py` | Plate/character accuracy + latency on `test_set/` |
| `label_tool.py` | Tool used to hand-label the 200 test plates |
| `demo.py` | Generates `docs/demo.jpg` |
| `test_set/` | 200 test images + `labels.csv` |
| `results/` | Evaluation outputs (summary JSON, per-image errors, notes) |
| `train_model.py` | YOLOv8n training script (50 epochs, `model/mydata.yaml`) |
| `runs/detect/train4/weights/best.pt` | Trained YOLOv8n plate detector |
| `static/` | Web UI (`index.html`) + sample image |

## Tech stack

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![YOLOv8](https://img.shields.io/badge/Ultralytics-YOLOv8-111F68?style=for-the-badge)
![PaddleOCR](https://img.shields.io/badge/PaddleOCR-PP--OCRv6-0062B0?style=for-the-badge)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)