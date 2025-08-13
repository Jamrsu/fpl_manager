#!/usr/bin/env python
import argparse
import pandas as pd
import numpy as np

from data.processing import build_players_table
from data.loader import load_events_df, load_fixtures_df, latest_snapshot_date
from models.optimizer import (
    optimize_squad, pick_starting_xi, choose_captain_vice, make_bench_order,
)

# Map FPL difficulty (1 easy .. 5 hard) to a multiplier.
# Tweak these to taste.
DIFF_MULT = {1: 1.25, 2: 1.10, 3: 1.00, 4: 0.90, 5: 0.80}

def current_or_next_event_id(events: pd.DataFrame):
    c = events.loc[events.get("is_current", False) == True, "id"]
    if not c.empty: return int(c.iloc[0])
    n = events.loc[events.get("is_next", False) == True, "id"]
    if not n.empty: return int(n.iloc[0])
    unfinished = events.loc[events.get("finished", False) == False, "id"].sort_values()
    return int(unfinished.iloc[0]) if not unfinished.empty else None

def team_multiplier_over_horizon(fixtures: pd.DataFrame, start_event: int, horizon: int) -> pd.Series:
    """Average difficulty multiplier per team across [start_event .. start_event+horizon-1]."""
    fx = fixtures.copy()
    fx = fx.loc[fx["event"].notna()].copy()
    if fx.empty:
        return pd.Series(dtype=float)

    fx["event"] = fx["event"].astype(int)
    window = fx[fx["event"].between(start_event, start_event + horizon - 1)]

    rows = []
    for _, r in window.iterrows():
        # Home
        d_h = DIFF_MULT.get(int(r["team_h_difficulty"]), 1.0)
        rows.append({"team_id": int(r["team_h"]), "mult": d_h})
        # Away
        d_a = DIFF_MULT.get(int(r["team_a_difficulty"]), 1.0)
        rows.append({"team_id": int(r["team_a"]), "mult": d_a})

    tm = pd.DataFrame(rows)
    if tm.empty:
        return pd.Series(dtype=float)
    # mean multiplier per team
    return tm.groupby("team_id")["mult"].mean()

def apply_horizon_pred(players: pd.DataFrame, team_mult: pd.Series, minutes_weight: float) -> pd.DataFrame:
    """
    Build horizon-aware 'pred' from:
      base = ep_next (fallback to points_per_game)  [fast proxy]
      minutes factor = chance_of_playing_next_round / 100
      difficulty factor = team_mult[team_id]
      pred = base * ((1-w) + w * minutes_prob) * team_mult
    """
    df = players.copy()

    base = pd.to_numeric(df.get("ep_next"), errors="coerce")
    if base.isna().all():
        base = pd.to_numeric(df.get("points_per_game"), errors="coerce").fillna(0.0)
    else:
        base = base.fillna(pd.to_numeric(df.get("points_per_game"), errors="coerce").fillna(0.0))

    minutes_prob = pd.to_numeric(df.get("chance_of_playing_next_round", 100), errors="coerce").fillna(100.0) / 100.0
    w = float(minutes_weight)

    # Map team multiplier
    df["team_mult"] = df["team_id"].map(team_mult).fillna(1.0)

    df["pred"] = base * ((1 - w) + w * minutes_prob) * df["team_mult"]
    return df

def estimate_week(players_raw: pd.DataFrame, fixtures: pd.DataFrame, start_event: int, k: int, minutes_weight: float):
    """
    Estimate expected points if we play the chip k GWs ahead of start_event.
    Re-optimizes squad & XI using a horizon-aware 'pred'.
    """
    team_mult = team_multiplier_over_horizon(fixtures, start_event=start_event, horizon=k)
    p = apply_horizon_pred(players_raw, team_mult=team_mult, minutes_weight=minutes_weight)

    # Re-optimize the SQUAD for this horizon (important so outputs vary week-to-week)
    squad, _ = optimize_squad(p)
    # Risk-aware XI (uses 'pred' already)
    xi, _ = pick_starting_xi(squad, minutes_weight=minutes_weight)
    xi = choose_captain_vice(xi)
    bench = make_bench_order(squad, xi["id"].tolist())

    # Compute simple chip returns
    xi_pred = float(pd.to_numeric(xi["pred"], errors="coerce").fillna(0.0).sum())
    cap_pred = float(pd.to_numeric(xi.loc[xi["is_captain"], "pred"], errors="coerce").fillna(0.0).sum())
    bench_pred = float(pd.to_numeric(bench.get("pred", 0), errors="coerce").fillna(0.0).sum())

    normal = xi_pred + cap_pred         # base XI + normal captain extra
    tc = xi_pred + 2.0 * cap_pred       # base XI + +2x captain
    bb = normal + bench_pred            # normal + bench

    return {"base": xi_pred, "normal": normal, "tc": tc, "bb": bb, "cap": cap_pred, "bench": bench_pred}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lookahead", type=int, default=8, help="How many future GWs to simulate")
    ap.add_argument("--minutes-weight", type=float, default=0.25, help="0..1 minutes safety weight")
    args = ap.parse_args()

    date = latest_snapshot_date()
    events = load_events_df(date)
    fixtures = load_fixtures_df(date)
    start_event = current_or_next_event_id(events)
    if start_event is None:
        print("No current/next event available.")
        return

    players_raw = build_players_table(date)

    rows = []
    for k in range(1, args.lookahead + 1):
        out = estimate_week(players_raw, fixtures, start_event, k, args.minutes_weight)
        rows.append({"gw_offset": k, **out})

    df = pd.DataFrame(rows)
    tc_best = int(df.loc[df["tc"].idxmax(), "gw_offset"])
    bb_best = int(df.loc[df["bb"].idxmax(), "gw_offset"])

    pd.options.display.float_format = lambda x: f"{x:.2f}"
    print(f"\n=== Chip scheduling over next {args.lookahead} GWs (minutes_weight={args.minutes_weight}) ===")
    print(df.to_string(index=False))
    print(f"\nSuggested Triple Captain in +{tc_best} GW (tc={df.loc[df['gw_offset']==tc_best, 'tc'].item():.2f})")
    print(f"Suggested Bench Boost in +{bb_best} GW (bb={df.loc[df['gw_offset']==bb_best, 'bb'].item():.2f})")

if __name__ == "__main__":
    main()
