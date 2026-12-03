import argparse, csv, json, re, sys, time
from datetime import date
from pathlib import Path
import cv2

sys.stdout.reconfigure(encoding="utf-8")
from pipeline import detect_plate, read_plate, read_plate_ocr 

TEST_CSV = Path("test_set/labels.csv")
TEST_IMG = Path("test_set/images")
OUT = Path("results")

def normalize(s):
    return re.sub(r"[^A-Z0-9]", "", (s or "").upper())

def levenshstein(a, b):
    prev = list(range(len(b)+1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j]+1, cur[j-1]+1, prev[j-1]+(ca != cb)))
        prev = cur
    return prev[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="baseline")
    ap.add_argument("--reader", choices=["svm", "paddle"], default="svm")
    args = ap.parse_args()
    name = args.name
    reader = read_plate if args.reader == "svm" else read_plate_ocr

    rows = list(csv.DictReader(open(TEST_CSV, encoding="utf-8")))
    OUT.mkdir(exist_ok=True)

    plate_ok = char_edits = char_total = missed = 0
    times, errors = [], []
    for i, r in enumerate(rows, 1):
        gt = r["plate"]
        img = cv2.imread(str(TEST_IMG / r["filename"]))
        t0 = time.perf_counter()
        crop = detect_plate(img)
        pred = None if crop is None else normalize(reader(crop))
        times.append(time.perf_counter() - t0)

        if pred is None:
            missed +=1
            dist = len(gt)
        else:
            dist = levenshstein(pred, gt)
        char_edits += min(dist, len(gt))
        char_total += len(gt)
        if pred == gt:
            plate_ok += 1
        else:
            errors.append({"filename": r["filename"], "gt": gt, "pred": "" if pred is None else pred,
                           "type": "detect_miss" if pred is None else "read_error", "edits": dist})
        print(f"\r{i}/{len(rows)}", end ="")
    print()


    n = len(rows)
    summary = {
        "name": name,
        "date": date.today().isoformat(),
        "images": n,
        "unique_plates": len({r["plate"] for r in rows}),
        "detect_miss": missed,
        "plate_accuracy": round(plate_ok/n, 4),
        "char_accuracy": round(1 - char_edits/char_total, 4),
        "avg_ms_per_image": round(1000*sum(times)/n, 1),
        "char_metric": "1 - Levenshtein(pred, gt) / len(gt), cộng dồn trên toàn bộ ảnh",
    }

    with open(OUT / f"{name}_errors.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["filename", "gt", "pred", "type", "edits"])
        w.writeheader()
        w.writerows(sorted(errors, key=lambda e: -e["edits"]))
    (OUT / f"{name}_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Ảnh test:            {n} ({summary['unique_plates']} biển khác nhau)")
    print(f"YOLO không thấy biển: {missed}")
    print(f"Đúng nguyên biển:     {plate_ok}/{n} = {summary['plate_accuracy']:.1%}")
    print(f"Đúng từng ký tự:      {summary['char_accuracy']:.1%}")
    print(f"Thời gian trung bình: {summary['avg_ms_per_image']} ms/ảnh")
    print(f"Đã ghi: {OUT / (name + '_summary.json')}, {OUT / (name + '_errors.csv')}")


if __name__ == "__main__":
    main()