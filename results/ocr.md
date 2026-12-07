# PaddleOCR: YOLOv8n + PaddleOCR PP-OCRv6 (03/12/2026)
- Test 200 ảnh (81 biển khác nhau, cùng bộ với baseline):
  - YOLO trượt: 0
  - Đúng nguyên biển: 98.5% (baseline 5.5%)
  - Đúng từng ký tự: 99.8% (baseline 66.1%)
  - ~558 ms/ảnh trên CPU (i5-1135G7), baseline ~50 ms → chậm hơn ~10 lần
- Lỗi còn lại (3 biển): 2 biển có vật (dây/ăng-ten) che mất số "5" ngay trên ảnh gốc, 1 biển do khung YOLO cắt lẹm mép trái