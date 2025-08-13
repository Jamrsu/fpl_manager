"""
Helpers to load the latest snapshot into pandas DataFrames.
"""

from __future__ import annotations
import os
import json
import datetime as dt
from typing import Optional

import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(__file__), "storage")
RAW_DIR = os.path.join(DATA_DIR, "raw")

def _is_yyyy_mm_dd(name: str) -> bool:
    try:
        dt.date.fromisoformat(name)
        return True
    except ValueError:
        return False

def latest_snapshot_date() -> str:
    dates = [d for d in os.listdir(RAW_DIR) if os.path.isdir(os.path.join(RAW_DIR, d)) and _is_yyyy_mm_dd(d)]
    if not dates:
        raise FileNotFoundError("No snapshots found in data/storage/raw")
    return sorted(dates)[-1]

def _load_json(path: str):
    with open(path, "r") as f:
        return json.load(f)

def load_players_df(date: Optional[str] = None) -> pd.DataFrame:
    date = date or latest_snapshot_date()
    path = os.path.join(RAW_DIR, date, "players.json")
    data = _load_json(path)
    return pd.DataFrame(data)

def load_teams_df(date: Optional[str] = None) -> pd.DataFrame:
    date = date or latest_snapshot_date()
    path = os.path.join(RAW_DIR, date, "teams.json")
    data = _load_json(path)
    return pd.DataFrame(data)

def load_events_df(date: Optional[str] = None) -> pd.DataFrame:
    date = date or latest_snapshot_date()
    path = os.path.join(RAW_DIR, date, "events.json")
    data = _load_json(path)
    return pd.DataFrame(data)

def load_fixtures_df(date: Optional[str] = None, event: Optional[int] = None) -> pd.DataFrame:
    date = date or latest_snapshot_date()
    name = f"fixtures{'_'+str(event) if event is not None else ''}.json"
    path = os.path.join(RAW_DIR, date, name)
    data = _load_json(path)
    return pd.DataFrame(data)
