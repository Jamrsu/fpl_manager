#!/usr/bin/env python
import argparse

from data.processing import build_players_table, add_upcoming_fixture_difficulty

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=3)
    args = ap.parse_args()

    players = build_players_table()
    players = add_upcoming_fixture_difficulty(players, horizon=args.horizon)

    # choose difficulty column dynamically
    fd_col = "fixdiff_upcoming"
    if fd_col not in players.columns:
        fd_candidates = [c for c in players.columns if c.startswith("fixdiff_next_")]
        fd_col = fd_candidates[0] if fd_candidates else None

    cols = [
        "web_name", "position", "team_short", "price",
        "form", "points_per_game", "selected_by_percent", "ep_next"
    ]
    if fd_col:
        cols.append(fd_col)
    cols = [c for c in cols if c in players.columns]

    # tidy numerics
    for c in ("price","form","points_per_game","selected_by_percent","ep_next"):
        if c in players.columns:
            players[c] = players[c].astype(float).round(2)
    if fd_col and fd_col in players.columns:
        players[fd_col] = players[fd_col].astype(float).round(2)

    out = (
        players[cols]
        .sort_values(["position","team_short","web_name"])
        .head(20)
        .to_string(index=False)
    )
    print(out)

if __name__ == "__main__":
    main()
