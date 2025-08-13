# fpl_manager/models/xg_elo.py
from __future__ import annotations
import pandas as pd
import numpy as np

K = 12.0      # update speed
HFA = 0.10    # home advantage (as a fraction of 400 Elo points)
CLIP = 50.0   # cap deltas

def _expected_score(diff: float) -> float:
    return 1.0 / (1.0 + 10 ** (-diff / 400.0))

def _match_expected(home_rating: float, away_rating: float, hfa: float) -> float:
    return _expected_score((home_rating + hfa*400.0) - away_rating)

def _actual_from_xg(xg_h: float, xg_a: float) -> float:
    if (xg_h + xg_a) <= 0:
        return 0.5
    return 0.5 + 0.5 * np.tanh((xg_h - xg_a) / 1.5)

def run_xg_elo(fixtures: pd.DataFrame, start_rating: float = 1500.0, use_xg: bool = True) -> pd.DataFrame:
    """
    fixtures columns expected:
      team_h, team_a, event, and either (xg_h, xg_a) or (goals_h, goals_a / team_h_score, team_a_score)
    Returns long table: [event, team_id, rating]
    """
    teams = pd.unique(pd.concat([fixtures["team_h"], fixtures["team_a"]], ignore_index=True))
    ratings = {int(t): start_rating for t in teams}
    rows = []
    fx = fixtures.sort_values(["event"]).copy()
    for _, r in fx.iterrows():
        th, ta = int(r["team_h"]), int(r["team_a"])
        reh, rea = ratings[th], ratings[ta]
        eh = _match_expected(reh, rea, HFA)
        if use_xg and "xg_h" in r and "xg_a" in r:
            ah = _actual_from_xg(float(r["xg_h"]), float(r["xg_a"]))
        else:
            gh = float(r.get("goals_h", r.get("team_h_score", 0.0)))
            ga = float(r.get("goals_a", r.get("team_a_score", 0.0)))
            ah = 1.0 if gh > ga else (0.0 if gh < ga else 0.5)
        delta_h = np.clip(12.0 * (ah - eh), -CLIP, CLIP)
        delta_a = -delta_h
        ratings[th] = reh + delta_h
        ratings[ta] = rea + delta_a
        rows.append({"event": int(r["event"]), "team_id": th, "rating": ratings[th]})
        rows.append({"event": int(r["event"]), "team_id": ta, "rating": ratings[ta]})
    return pd.DataFrame(rows)

def multipliers_for_event(out_ratings: pd.DataFrame, event: int) -> pd.Series:
    """Convert ratings to normalized (~mean 1.0) attack-side multipliers per team for this event."""
    r = (out_ratings[out_ratings["event"] == event]
         .set_index("team_id")["rating"])
    if r.empty:
        return pd.Series(dtype=float)
    z = (r - r.mean()) / (r.std() if r.std() else 1.0)
    mult = 1.0 - 0.12 * z
    mult = mult.clip(lower=0.82, upper=1.18)
    return mult / mult.mean()
