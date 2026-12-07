import re
from pathlib import Path
import cv2
import numpy as np
from pipeline import read_plate_ocr, yolo

FILES = ["b02ce17d-40584.jpg", "b078af00-7104.jpg", "fc0528b7-40866.jpg"]   # 3 ảnh trong test_set
Path("docs").mkdir(exist_ok=True)

tiles = []
for f in FILES:
    img = cv2.imread("test_set/images/" + f)
    boxes = yolo(img, verbose=False)[0].boxes
    x1, y1, x2, y2 = map(int, boxes[int(boxes.conf.argmax())].xyxy[0])
    text = re.sub(r"[^A-Z0-9]", "", read_plate_ocr(img[y1:y2, x1:x2]).upper())
    cv2.rectangle(img, (x1,y1), (x2,y2), (0,225,0), 3)
    cv2.putText(img, text, (x1, max(30, y1-10)), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,225,0), 3)
    tiles.append(cv2.resize(img, (480, 360)))

cv2.imwrite("docs/demo.jpg", np.hstack(tiles)) # 3 ảnh ghép ngang
print("Đã ghi docs/demo.jpg")
