"""
Step 8 - Check YOLO training results.

What this does:
- Reads runs/detect/train/results.csv
- Prints the metrics from the LAST epoch (final precision, recall, mAP)
- Confirms where best.pt is saved

Run it from your project folder:
    python check_training_results.py
"""

import pandas as pd
from pathlib import Path

# If your training folder has a different name (train2, train3, etc.
# because you re-ran training), change this path.
RESULTS_CSV = Path("runs/detect/train-2/results.csv")
BEST_WEIGHTS = Path("runs/detect/train-2/weights/best.pt")

def main():
    if not RESULTS_CSV.exists():
        print(f"Could not find {RESULTS_CSV}")
        print("Check your runs/detect/ folder - it might be named train2, train3, etc.")
        return

    df = pd.read_csv(RESULTS_CSV)
    df.columns = [c.strip() for c in df.columns]  # clean up column names

    last_row = df.iloc[-1]

    print("=== Final epoch metrics ===")
    print(f"Epoch: {int(last_row['epoch'])}")

    # Column names can vary slightly between Ultralytics versions,
    # so we try a few common ones.
    def get_metric(possible_names):
        for name in possible_names:
            if name in last_row:
                return last_row[name]
        return "not found"

    precision = get_metric(["metrics/precision(B)", "metrics/precision"])
    recall = get_metric(["metrics/recall(B)", "metrics/recall"])
    map50 = get_metric(["metrics/mAP50(B)", "metrics/mAP50"])
    map5095 = get_metric(["metrics/mAP50-95(B)", "metrics/mAP50-95"])

    print(f"Precision:   {precision}")
    print(f"Recall:      {recall}")
    print(f"mAP50:       {map50}")
    print(f"mAP50-95:    {map5095}")

    print()
    if BEST_WEIGHTS.exists():
        print(f"Best weights found at: {BEST_WEIGHTS.resolve()}")
    else:
        print(f"WARNING: could not find {BEST_WEIGHTS}")

if __name__ == "__main__":
    main()