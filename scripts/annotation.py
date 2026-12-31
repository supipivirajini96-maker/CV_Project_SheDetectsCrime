# scripts/make_annotations.py
import os
import csv
import glob

DATASET_DIR = "dataset"
OUTPUT_CSV = "annotations.csv"
CLASSES = ["Normal", "Fighting", "Robbery", "Shooting"]

def make_annotations(dataset_dir=DATASET_DIR, out_csv=OUTPUT_CSV):
    rows = []
    for cls in CLASSES:
        folder = os.path.join(dataset_dir, cls)
        if not os.path.exists(folder):
            print(f"Warning: folder not found: {folder}")
            continue
        for path in glob.glob(os.path.join(folder, "*.mp4")) + glob.glob(os.path.join(folder, "*.avi")) + glob.glob(os.path.join(folder, "*.mpeg")):
            rows.append([path, cls])

    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["video_path", "label"])
        writer.writerows(rows)

    print(f"Wrote {len(rows)} entries to {out_csv}")

if __name__ == "__main__":
    make_annotations()
