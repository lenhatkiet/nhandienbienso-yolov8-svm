import cv2
import joblib
import numpy as np
from ultralytics import YOLO

# Load model 1 lần khi import (main.py load lại YOLO mỗi lần bấm nút → rất chậm khi chạy 200 ảnh)
yolo = YOLO("runs/detect/train4/weights/best.pt")
svm = joblib.load("model/svm_model.pkl")


def detect_plate(img_bgr):
    boxes = yolo(img_bgr, verbose=False)[0].boxes
    if len(boxes) == 0:
        return None
    best = boxes[int(boxes.conf.argmax())]
    x1, y1, x2, y2 = map(int, best.xyxy[0])
    crop = img_bgr[max(0, y1):y2, max(0, x1):x2]
    return crop if crop.size else None


def predict_character(roi):
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    x = cv2.resize(gray, (32, 32)).flatten().reshape(1, -1)
    return str(svm.predict(x)[0])


def read_plate(plate_bgr):
    img = cv2.resize(plate_bgr, (500, 160))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 90, 255, cv2.THRESH_BINARY_INV)
    kernel = np.ones((3, 3), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=lambda c: cv2.boundingRect(c)[0])   # chỉ sắp theo trục x

    chars = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = w * h
        if 10 < w < 60 and 60 < h < 150 and 1500 < area < 10000:
            pad = 8
            roi = img[max(y - pad, 0):y + h + pad, max(x - pad, 0):x + w + pad]
            chars.append(predict_character(roi))
    return "".join(chars)

_ocr = None

def read_plate_ocr(plate_bgr):
    global _ocr
    if _ocr is None:
        from paddleocr import PaddleOCR
        _ocr = PaddleOCR(lang="en",
                         use_doc_orientation_classify=False,
                         use_doc_unwarping=False,
                         use_textline_orientation=False,
                         enable_mkldnn=False)
    res = _ocr.predict(plate_bgr)[0]
    lines = sorted(zip(res["rec_polys"], res["rec_texts"]), key=lambda pt: pt[0][:, 1].mean())
    return "".join(text for _, text in lines)

    

def recognize(img_bgr):
    plate = detect_plate(img_bgr)
    if plate is None:
        return None
    return read_plate(plate)


if __name__ == "__main__":
    # Tự kiểm tra nhanh trên 5 ảnh đầu của bộ test
    import csv
    rows = list(csv.DictReader(open("test_set/labels.csv", encoding="utf-8")))[:5]
    for r in rows:
        pred = recognize(cv2.imread("test_set/images/" + r["filename"]))
        print(f"{r['filename']:<24} đúng: {r['plate']:<10} đoán: {pred}")