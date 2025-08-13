"""
Builds tidy, analysis-ready DataFrames from raw snapshots.
- Players table with readable columns and numeric types
- Optional join of upcoming fixture difficulty (next N GWs)
"""

from __future__ import annotations
import pandas as pd
from typing import Optional

from .loader import (
    load_players_df,
    load_teams_df,
    load_events_df,
    load_fixtures_df,
    latest_snapshot_date,
)
from utils.constants import POSITION_MAP, STATUS_MAP


def _to_num(s):
    return pd.to_numeric(s, errors="coerce")


def _current_or_next_event_id(events: pd.DataFrame) -> Optional[int]:
    # Prefer current GW; else next GW; else first unfinished GW.
    cur = events.loc[events.get("is_current", False) == True, "id"]
    if not cur.empty:
        return int(cur.iloc[0])
    nxt = events.loc[events.get("is_next", False) == True, "id"]
    if not nxt.empty:
        return int(nxt.iloc[0])
    unfinished = events.loc[events.get("finished", False) == False, "id"].sort_values()
    return int(unfinished.iloc[0]) if not unfinished.empty else None


def build_players_table(date: Optional[str] = None) -> pd.DataFrame:
    """Return a cleaned players table with readable columns and numeric types."""
    date = date or latest_snapshot_date()

    players = load_players_df(date)
    teams = load_teams_df(date)[["id", "name", "short_name"]].rename(
        columns={"id": "team_id", "name": "team_name", "short_name": "team_short"}
    )

    # select/rename core columns
    cols = [
        "id", "web_name", "first_name", "second_name", "team",
        "element_type", "status", "news",
        "now_cost", "total_points", "points_per_game", "form", "selected_by_percent",
        "minutes", "goals_scored", "assists", "clean_sheets",
        "goals_conceded", "ict_index", "bps", "bonus",
        "chance_of_playing_next_round", "chance_of_playing_this_round",
        "ep_next", "ep_this",
    ]
    cols = [c for c in cols if c in players.columns]
    df = players[cols].copy()

    # readable fields
    df["position"] = df["element_type"].map(POSITION_MAP).fillna(df["element_type"])
    df["team_id"] = df["team"]
    df["status_text"] = df["status"].map(STATUS_MAP).fillna(df["status"])

    # price in £m (now_cost is tenths of a million)
    df["price"] = _to_num(df["now_cost"]) / 10.0

    # numerics
    for c in ["total_points", "minutes", "goals_scored", "assists", "clean_sheets",
              "goals_conceded", "bps", "bonus"]:
        if c in df.columns:
            df[c] = _to_num(df[c])

    for c in ["points_per_game", "form", "ict_index", "selected_by_percent",
              "chance_of_playing_next_round", "chance_of_playing_this_round",
              "ep_next", "ep_this"]:
        if c in df.columns:
            df[c] = _to_num(df[c])

    # join team names
    df = df.merge(teams, on="team_id", how="left")

    # nice column order
    front = [
        "id", "web_name", "first_name", "second_name",
        "position", "team_short", "team_name", "price",
        "status_text",
        "total_points", "points_per_game", "form", "selected_by_percent",
        "ep_next",
    ]
    ordered = [c for c in front if c in df.columns] + [c for c in df.columns if c not in front]
    return df[ordered]

def add_upcoming_fixture_difficulty(
    players_df: pd.DataFrame,
    date: Optional[str] = None,
    start_event: Optional[int] = None,
    horizon: Optional[int] = None,
    end_event: Optional[int] = None,
    end_date: Optional[str] = None,
) -> pd.DataFrame:
    """
    Adds per-player fixture difficulty over a dynamic horizon.

    You can specify:
    - horizon (int): number of gameweeks ahead
    - end_event (int): stop at this gameweek number
    - end_date (YYYY-MM-DD): stop at fixtures before this date

    Priority:
    1) end_event
    2) end_date
    3) horizon
    """
    date = date or latest_snapshot_date()
    events = load_events_df(date)
    fixtures = load_fixtures_df(date)

    if start_event is None:
        start_event = _current_or_next_event_id(events)

    if start_event is None:
        out = players_df.copy()
        out["fixdiff_upcoming"] = pd.NA
        return out

    # If end_event given, use it
    if end_event is not None:
        final_event = end_event

    # If end_date given, find the last event before that date
    elif end_date is not None:
        fixtures["kickoff_time"] = pd.to_datetime(fixtures["kickoff_time"])
        valid = fixtures.loc[
            fixtures["kickoff_time"] < pd.to_datetime(end_date), "event"
        ].dropna()
        final_event = int(valid.max()) if not valid.empty else start_event

    # Else fall back to horizon
    elif horizon is not None:
        final_event = start_event + horizon - 1

    # Default: just do next 3 GWs if nothing specified
    else:
        final_event = start_event + 2

    # Filter fixtures
    fx = fixtures.loc[fixtures["event"].notna()].copy()
    fx["event"] = fx["event"].astype(int)
    fx = fx[fx["event"].between(start_event, final_event)]

    rows = []
    for _, r in fx.iterrows():
        rows.append({"team_id": int(r["team_h"]), "event": int(r["event"]), "diff": int(r["team_h_difficulty"])})
        rows.append({"team_id": int(r["team_a"]), "event": int(r["event"]), "diff": int(r["team_a_difficulty"])})

    diff = pd.DataFrame(rows)
    if diff.empty:
        out = players_df.copy()
        out["fixdiff_upcoming"] = pd.NA
        return out

    # Average difficulty per team over this range
    team_diff = (
        diff.groupby("team_id")["diff"]
        .mean()
        .rename("fixdiff_upcoming")
        .reset_index()
    )

    return players_df.merge(team_diff, on="team_id", how="left")



# def add_upcoming_fixture_difficulty(
#     players_df: pd.DataFrame,
#     date: Optional[str] = None,
#     start_event: Optional[int] = None,
#     horizon: int = 3,
# ) -> pd.DataFrame:
#     """
#     Adds per-player fixture difficulty over the next `horizon` gameweeks.
#     Computes per-team average difficulty from official FPL fixture difficulties.
#     """
#     date = date or latest_snapshot_date()
#     events = load_events_df(date)
#     fixtures = load_fixtures_df(date)

#     if start_event is None:
#         start_event = _current_or_next_event_id(events)

#     if start_event is None:
#         # No events info (pre-season far away?) – return unchanged with NaNs.
#         out = players_df.copy()
#         out[f"fixdiff_next_{horizon}"] = pd.NA
#         return out

#     # keep only upcoming fixtures in horizon
#     fx = fixtures.loc[fixtures["event"].notna()].copy()
#     fx["event"] = fx["event"].astype(int)
#     fx = fx[fx["event"].between(start_event, start_event + horizon - 1)]

#     # Build team->list of difficulties for the horizon
#     rows = []
#     for _, r in fx.iterrows():
#         # Home team difficulty
#         rows.append({"team_id": int(r["team_h"]), "event": int(r["event"]), "diff": int(r["team_h_difficulty"])})
#         # Away team difficulty
#         rows.append({"team_id": int(r["team_a"]), "event": int(r["event"]), "diff": int(r["team_a_difficulty"])})

#     diff = pd.DataFrame(rows)
#     if diff.empty:
#         out = players_df.copy()
#         out[f"fixdiff_next_{horizon}"] = pd.NA
#         return out

#     # Aggregate per team across horizon
#     team_diff = (
#         diff.groupby("team_id")["diff"]
#         .mean()
#         .rename(f"fixdiff_next_{horizon}")
#         .reset_index()
#     )

#     # Join back to players
#     out = players_df.merge(team_diff, on="team_id", how="left")
#     return out
