import re, time
import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException
from pipeline import detect_plate,  read_plate_ocr

app = FastAPI(title = "License Plate Recognition", version = "1.0")
read_plate_ocr(np.full((64,256,3), 255, np.uint8))  # Khởi tạo OCR để tránh lỗi khi gọi lần đầu tiên


@app.post("/predict")
def predict(file: UploadFile = File(...)):
    img = cv2.imdecode(np.frombuffer(file.file.read(), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Invalid image file")
    t = time.perf_counter()
    crop = detect_plate(img)
    plate = None if crop is None else re.sub(r"[^A-Z0-9]", "", read_plate_ocr(crop).upper())
    return {"plate": plate, "found": crop is not None, "ms": round((time.perf_counter() - t) * 1000)}