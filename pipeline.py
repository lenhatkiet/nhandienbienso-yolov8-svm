import cv2
from ultralytics import YOLO

# Load model 1 lần khi import (main.py load lại YOLO mỗi lần bấm nút → rất chậm khi chạy 200 ảnh)
yolo = YOLO("runs/detect/train4/weights/best.pt")



def detect_plate(img_bgr):
    """Trả về (ảnh cắt biển, [x1, y1, x2, y2], độ tin cậy) hoặc None nếu không thấy biển."""
    boxes = yolo(img_bgr, verbose=False)[0].boxes
    if len(boxes) == 0:
        return None
    best = boxes[int(boxes.conf.argmax())]
    x1, y1, x2, y2 = map(int, best.xyxy[0])
    crop = img_bgr[max(0, y1):y2, max(0, x1):x2]
    if crop.size == 0:
        return None
    return crop, [x1, y1, x2, y2], float(best.conf)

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
    det = detect_plate(img_bgr)
    return None if det is None else read_plate_ocr(det[0])


if __name__ == "__main__":
    # Tự kiểm tra nhanh trên 5 ảnh đầu của bộ test
    import csv
    rows = list(csv.DictReader(open("test_set/labels.csv", encoding="utf-8")))[:5]
    for r in rows:
        pred = recognize(cv2.imread("test_set/images/" + r["filename"]))
        print(f"{r['filename']:<24} đúng: {r['plate']:<10} đoán: {pred}")