#!/usr/bin/env python
import argparse

from data.processing import build_players_table, add_upcoming_fixture_difficulty

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pos", default="MID", help="GK/DEF/MID/FWD")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--horizon", type=int, default=3)
    args = ap.parse_args()

    players = build_players_table()
    players = add_upcoming_fixture_difficulty(players, horizon=args.horizon)

    cols = ["web_name","position","team_short","price",
            "form","points_per_game","selected_by_percent","ep_next"]
    fd_candidates = [c for c in players.columns if c in ("fixdiff_upcoming",) or c.startswith("fixdiff_next_")]
    if fd_candidates:
        cols.append(sorted(fd_candidates)[0])
    cols = [c for c in cols if c in players.columns]

    for c in ("price","form","points_per_game","selected_by_percent","ep_next"):
        if c in players.columns:
            players[c] = players[c].astype(float).round(2)
    for c in cols:
        if c.startswith("fixdiff") and c in players.columns:
            players[c] = players[c].astype(float).round(2)

    df = players[players["position"] == args.pos].copy()
    if "ep_next" not in df.columns:
        print("ep_next not available in snapshot.")
        return
    df = df[df["ep_next"].notna()]
    df["ep_next"] = df["ep_next"].astype(float)
    df = df.sort_values("ep_next", ascending=False)

    print(df[cols].head(args.n).to_string(index=False))

if __name__ == "__main__":
    main()
