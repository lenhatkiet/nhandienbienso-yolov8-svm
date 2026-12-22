import re, time
import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pipeline import detect_plate, read_plate_ocr

app = FastAPI(title="License Plate Recognition", version="1.0")
app.mount("/static", StaticFiles(directory="static"), name="static")   # phục vụ file trong static/
read_plate_ocr(np.full((64, 256, 3), 255, np.uint8))                  # warm-up Paddle
detect_plate(np.zeros((320, 320, 3), np.uint8))   # warm-up YOLO

@app.get("/", include_in_schema=False)     # trang chủ = giao diện web (ẩn khỏi /docs)
def index():
    return FileResponse("static/index.html")


@app.post("/predict")
def predict(file: UploadFile = File(...)):
    img = cv2.imdecode(np.frombuffer(file.file.read(), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Invalid image file")
    t = time.perf_counter()
    det = detect_plate(img)
    if det is None:
        return {"plate": None, "found": False, "box": None, "conf": None, "ms": round((time.perf_counter() - t) * 1000)}
    crop, box, conf = det
    plate = re.sub(r"[^A-Z0-9]", "", read_plate_ocr(crop).upper())
    return {"plate": plate, "found": True, "box": box, "conf": round(conf, 3), "ms": round((time.perf_counter() - t) * 1000)}
