# Baseline: YOLOv8n + contour + SVM (30/11/2026)
- Detect (val 296 ảnh): mAP50 = 1.0, mAP50-95 = 0.875
- Test 200 ảnh (81 biển khác nhau, ảnh lấy từ tập val):
  - YOLO trượt: 0
  - Đúng nguyên biển: 5.5%
  - Đúng từng ký tự: 66.1% (1 − Levenshtein/len)
  - ~48 ms/ảnh trên CPU (i5-1135G7)
- Lỗi chính: tách ký tự bằng contour hỏng, SVM nhầm 0/O