# fpl_manager/scripts/predict_next.py
#!/usr/bin/env python
import argparse, os
import pandas as pd

from data.processing import build_players_table
from data.loader import latest_snapshot_date, load_fixtures_df, load_events_df
from models.points_predictor import load_model, predict_next_points

DIFF_MULT = {1: 1.25, 2: 1.10, 3: 1.00, 4: 0.90, 5: 0.80}

def current_or_next_event_id(events: pd.DataFrame):
    cur = events.loc[events.get("is_current", False) == True, "id"]
    if not cur.empty: return int(cur.iloc[0])
    nxt = events.loc[events.get("is_next", False) == True, "id"]
    if not nxt.empty: return int(nxt.iloc[0])
    unfinished = events.loc[events.get("finished", False) == False, "id"].sort_values()
    return int(unfinished.iloc[0]) if not unfinished.empty else None

def team_multiplier_next(fixtures: pd.DataFrame, event: int) -> pd.Series:
    fx = fixtures.copy()
    fx = fx.loc[fx["event"].notna()]
    fx["event"] = fx["event"].astype(int)
    win = fx[fx["event"] == event]
    rows = []
    for _, r in win.iterrows():
        rows.append({"team_id": int(r["team_h"]), "mult": DIFF_MULT.get(int(r["team_h_difficulty"]), 1.0)})
        rows.append({"team_id": int(r["team_a"]), "mult": DIFF_MULT.get(int(r["team_a_difficulty"]), 1.0)})
    if not rows:
        return pd.Series(dtype=float)
    return pd.DataFrame(rows).groupby("team_id")["mult"].mean()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default=os.path.join("models","artifacts","predictor.pkl"))
    args = ap.parse_args()

    date = latest_snapshot_date()
    events = load_events_df(date)
    fixtures = load_fixtures_df(date)
    gw = current_or_next_event_id(events)

    players = build_players_table(date)
    bundle = load_model(args.model)
    tm = team_multiplier_next(fixtures, gw) if gw else None

    out = predict_next_points(players, bundle, team_multiplier=tm)

    # Show a quick top list
    cols = ["web_name","position","team_short","price","pred_ml"]
    print(out[cols].sort_values("pred_ml", ascending=False).head(20).to_string(index=False))

    # Save for downstream steps
    os.makedirs("models/artifacts", exist_ok=True)
    out_path = os.path.join("models","artifacts","pred_next.csv")
    out.to_csv(out_path, index=False)
    print(f"\nSaved predictions → {out_path}")

if __name__ == "__main__":
    main()
