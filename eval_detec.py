from ultralytics import YOLO
m = YOLO("runs/detect/train4/weights/best.pt")  # load a custom model
r = m.val(data="model/mydata.yaml", split ="val")
print(r.box.map50, r.box.map)
