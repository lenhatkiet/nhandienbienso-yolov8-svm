import csv, random, shutil, re
from pathlib import Path
import cv2
import sys
sys.stdout.reconfigure(encoding="utf-8")   # Git Bash trên Windows mặc định cp1252, không in được tiếng Việt / "→"

SRC_IMG = Path("dataset/images/val")
SRC_LBL = Path("dataset/labels/val")
OUT_DIR = Path("test_set/images")
CSV = Path("test_set/labels.csv")
N = 200

OUT_DIR.mkdir(parents=True, exist_ok=True)

# Chọn cố định 200 ảnh (seed 42 → lần nào chạy cũng ra đúng 200 ảnh đó)
all_imgs = sorted(p for p in SRC_IMG.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
random.seed(42)
pool = random.sample(all_imgs, len(all_imgs))   # xáo trộn toàn bộ, ảnh bị bỏ qua sẽ lấy ảnh kế

# Đọc các nhãn đã gõ (để chạy tiếp được nếu lỡ tắt giữa chừng)
done = {}
if CSV.exists():
    with open(CSV, encoding="utf-8") as f:
        done = {r["filename"]: r["plate"] for r in csv.DictReader(f)}
new_file = not CSV.exists()
f = open(CSV, "a", newline="", encoding="utf-8")
w = csv.writer(f)
if new_file:
    w.writerow(["filename", "plate"])

def plate_box(lbl_path, W, H):
    if not lbl_path.exists():
        return None
    v = list(map(float, lbl_path.read_text().split()[1:]))
    if len(v) >= 8:                      # polygon 4 góc → lấy min/max
        xs, ys = v[0::2], v[1::2]
        x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
    elif len(v) == 4:                    # cx cy w h
        cx, cy, bw, bh = v
        x1, x2, y1, y2 = cx - bw/2, cx + bw/2, cy - bh/2, cy + bh/2
    else:
        return None
    return int(x1 * W), int(y1 * H), int(x2 * W), int(y2 * H)

def plate_crop(img, lbl_path):
    H, W = img.shape[:2]
    box = plate_box(lbl_path, W, H)
    if box is None:
        return None
    x1, y1, x2, y2 = box
    pw, ph = x2 - x1, y2 - y1
    crop = img[max(0, y1 - ph//5):y2 + ph//5, max(0, x1 - pw//10):x2 + pw//10]
    return cv2.resize(crop, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC) if crop.size else None

count = len(done)
for p in pool:
    if count >= N:
        break
    if p.name in done:
        continue
    img = cv2.imread(str(p))
    cv2.imshow("Anh goc", cv2.resize(img, (640, 480)))
    crop = plate_crop(img, SRC_LBL / (p.stem + ".txt"))
    if crop is not None:
        cv2.imshow("Bien so (phong to)", crop)
    for _ in range(10):      # cho cửa sổ đủ thời gian vẽ ảnh mới (Windows cần nhiều hơn 1ms)
        cv2.waitKey(20)
    s = input(f"[{count+1}/{N}] {p.name} → biển số (Enter = bỏ qua, q = thoát): ").strip()
    if s.lower() == "q":
        break
    plate = re.sub(r"[^A-Z0-9]", "", s.upper())   # chuẩn hoá: viết hoa, bỏ - . khoảng trắng
    if not plate:
        continue
    shutil.copy2(p, OUT_DIR / p.name)
    w.writerow([p.name, plate]); f.flush()
    count += 1

f.close()
cv2.destroyAllWindows()
print(f"Xong: {count} ảnh có nhãn trong {CSV}")