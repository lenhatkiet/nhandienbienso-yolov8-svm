import csv, time
import cv2
from pipeline import detect_plate
from paddleocr import PaddleOCR


ocr = PaddleOCR(lang="en",
                use_doc_orientation_classify=False,   # tắt xoay/nắn trang: ảnh biển số không cần
                use_doc_unwarping=False,
                use_textline_orientation=False,
                enable_mkldnn=False)

rows = list(csv.DictReader(open("test_set/labels.csv", encoding="utf-8")))[:10]

for r in rows:
    plate = detect_plate(cv2.imread("test_set/images/" + r["filename"]))
    t = time.perf_counter()
    res = ocr.predict(plate)[0]
    ms = (time.perf_counter() - t) * 1000
    print(r["plate"], res["rec_texts"], f"{ms:.0f} ms")


