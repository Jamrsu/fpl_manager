# fpl_manager/scripts/train_predictor.py
#!/usr/bin/env python
import argparse, os
from data.loader import latest_snapshot_date
from models.points_predictor import train_ridge

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", type=str, default=None, help="Snapshot date; default latest")
    ap.add_argument("--lookback", type=int, default=5)
    args = ap.parse_args()

    date = args.date or latest_snapshot_date()
    res = train_ridge(date, model_dir=os.path.join("models", "artifacts"), lookback=args.lookback)
    print(f"Trained on {res.n_samples} samples, approx MAE={res.mae_cv:.3f}")
    print(f"Saved model → {res.model_path}")

if __name__ == "__main__":
    main()
