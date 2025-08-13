"""
Exports processed tables to data/storage/processed/<date>/ as Parquet.
"""

from __future__ import annotations
import os
import logging
import numpy as np
import pandas as pd

from .processing import build_players_table, add_upcoming_fixture_difficulty
from .loader import latest_snapshot_date
from models.feature_engineering import (
    RollingCfg, add_player_rollups, build_team_opponent_profiles, merge_fixture_strength
)
log = logging.getLogger(__name__)

def make_training_table(players_events: pd.DataFrame,
                        fixtures: pd.DataFrame,
                        xgelo_df: pd.DataFrame | None) -> pd.DataFrame:
    """
    Returns a denormalized table for ML: one row per (player, season, gw) with engineered features.
    """
    # 1) rolling on player side
    feats = add_player_rollups(players_events, RollingCfg())

    # 2) opponent defensive profiles (optional join if you want explicit rates)
    opp = build_team_opponent_profiles(players_events)
    feats = feats.merge(opp, on=["season","team_id","gw"], how="left")

    # 3) attach fixture strength (xG-Elo multipliers)
    feats = merge_fixture_strength(feats, fixtures, xgelo_df)

    # 4) choose final feature columns here or leave to predictor
    return feats


def export_processed(date: str | None = None, horizon: int = 3) -> str:
    date = date or latest_snapshot_date()
    outdir = os.path.join(os.path.dirname(__file__), "storage", "processed", date)
    os.makedirs(outdir, exist_ok=True)

    players = build_players_table(date)
    players = add_upcoming_fixture_difficulty(players, date=date, horizon=horizon)

    outpath = os.path.join(outdir, "players.parquet")
    players.to_parquet(outpath, index=False)
    print(f"Wrote {outpath}")
    return outpath

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Export processed FPL tables.")
    parser.add_argument("--date", type=str, default=None, help="Snapshot date (YYYY-MM-DD); default latest.")
    parser.add_argument("--horizon", type=int, default=3, help="Gameweeks ahead for fixdiff.")
    args = parser.parse_args()
    export_processed(args.date, args.horizon)
