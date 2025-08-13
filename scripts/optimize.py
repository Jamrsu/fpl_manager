#!/usr/bin/env python
"""
Optimize FPL squads either by:
- Exact cumulative (fixed squad) across a horizon (non-simulation path), or
- Per-GW simulation: pick XI each GW and sum returns; keep squad fixed or reopt it weekly.

Examples:
  PYTHONPATH=. python scripts/optimize.py --horizon 5 --metric ep
  PYTHONPATH=. python scripts/optimize.py --horizon 5 --metric ml --simulate-xi
  PYTHONPATH=. python scripts/optimize.py --horizon 6 --simulate-xi --reopt-squad --metric ml --chip-week 3 --triple-captain
"""

from __future__ import annotations
from pathlib import Path
import argparse
import pandas as pd

from data.processing import build_players_table
from data.loader import latest_snapshot_date, load_events_df, load_fixtures_df
from models.optimizer import (
    optimize_squad, pick_starting_xi, make_bench_order,
    choose_captain_vice
)

# Optional xG-Elo ratings
HAS_XGELO = False
try:
    from models.xg_elo import run_xg_elo, multipliers_for_event as elo_multipliers_for_event
    HAS_XGELO = True
except Exception:
    HAS_XGELO = False

# Fallback FPL difficulty → multiplier
DIFF_MULT = {1: 1.18, 2: 1.08, 3: 1.00, 4: 0.92, 5: 0.85}


# ------------------------- helpers -------------------------

def current_or_next_event_id(events: pd.DataFrame) -> int | None:
    cur = events.loc[events.get("is_current", False) == True, "id"]
    if not cur.empty:
        return int(cur.iloc[0])
    nxt = events.loc[events.get("is_next", False) == True, "id"]
    if not nxt.empty:
        return int(nxt.iloc[0])
    unfinished = events.loc[events.get("finished", False) == False, "id"].sort_values()
    return int(unfinished.iloc[0]) if not unfinished.empty else None


def fpl_multipliers_for_event(fixtures: pd.DataFrame, event: int) -> pd.Series:
    """Team multipliers from FPL 1–5 difficulty for a single event, normalized to mean ≈ 1."""
    fx = fixtures.copy()
    fx = fx.loc[fx["event"].notna()].copy()
    if fx.empty:
        return pd.Series(dtype=float)
    fx["event"] = fx["event"].astype(int)
    win = fx[fx["event"] == event]
    if win.empty:
        return pd.Series(dtype=float)
    rows = []
    for _, r in win.iterrows():
        rows.append({"team_id": int(r["team_h"]), "mult": DIFF_MULT.get(int(r["team_h_difficulty"]), 1.0)})
        rows.append({"team_id": int(r["team_a"]), "mult": DIFF_MULT.get(int(r["team_a_difficulty"]), 1.0)})
    tm = pd.DataFrame(rows).groupby("team_id")["mult"].mean()
    m = tm.mean()
    return tm / m if m and m > 0 else tm


def team_multiplier_for_k(fixtures: pd.DataFrame, start_event: int, k: int, rating: str,
                          elo_table: pd.DataFrame | None) -> pd.Series:
    """Return per-team multiplier for the single GW at offset k (start_event + k - 1)."""
    target = start_event + k - 1
    if rating == "xgelo" and HAS_XGELO and elo_table is not None:
        return elo_multipliers_for_event(elo_table, target)
    return fpl_multipliers_for_event(fixtures, target)


def per_gw_pred(players: pd.DataFrame, metric: str, minutes_weight: float,
                tm: pd.Series, pred_ml_csv: Path = Path("models/artifacts/pred_next.csv")) -> pd.DataFrame:
    """
    Build per-GW predictions for THIS GW (NOT cumulative).
    base per-GW:
      - ep  -> ep_next (fallback points_per_game)
      - ml  -> pred_ml from pred_next.csv (fallback ep_next)
      - cum -> not per-GW; treat as ep (ep_next)
    Then apply minutes safety and this GW's team multiplier.
    """
    df = players.copy()
    # base
    if metric == "ml" and pred_ml_csv.exists():
        ml = pd.read_csv(pred_ml_csv)
        df = df.merge(ml[["id", "pred_ml"]], on="id", how="left")
        base = pd.to_numeric(df["pred_ml"], errors="coerce")
    else:
        base = pd.to_numeric(df.get("ep_next"), errors="coerce")
    base = base.fillna(pd.to_numeric(df.get("points_per_game"), errors="coerce").fillna(0.0))

    # minutes safety
    w = float(minutes_weight)
    minutes_prob = pd.to_numeric(df.get("chance_of_playing_next_round", 100), errors="coerce").fillna(100.0) / 100.0
    per = base * ((1 - w) + w * minutes_prob)

    # per-GW team multiplier
    df["team_mult"] = df["team_id"].map(tm).fillna(1.0)
    df["pred"] = per * df["team_mult"]
    return df


def parse_formation(s: str | None):
    if not s:
        return None
    parts = s.split("-")
    if len(parts) != 3:
        raise ValueError("Formation must look like D-M-F, e.g., 3-5-2")
    return tuple(int(x) for x in parts)  # type: ignore


def cumulative_pred_over_horizon(players_base: pd.DataFrame,
                                 fixtures: pd.DataFrame,
                                 start_event: int,
                                 horizon: int,
                                 metric: str,
                                 minutes_weight: float,
                                 rating: str,
                                 elo_table: pd.DataFrame | None,
                                 pred_ml_csv: Path = Path("models/artifacts/pred_next.csv")) -> pd.DataFrame:
    """
    EXACT cumulative for a fixed squad:
      For each player, sum per-GW predictions over k=1..H using that week’s team multiplier.
      Returns players with players['pred'] = cumulative horizon total.
    """
    df = players_base.copy()

    # per-GW base (ep_next or pred_ml)
    if metric == "ml" and pred_ml_csv.exists():
        ml = pd.read_csv(pred_ml_csv)
        df = df.merge(ml[["id", "pred_ml"]], on="id", how="left")
        base = pd.to_numeric(df["pred_ml"], errors="coerce")
    elif metric == "cum":
        # season-to-date total; use as-is (not horizon-scaled)
        df["pred"] = pd.to_numeric(df.get("total_points"), errors="coerce").fillna(0.0)
        return df
    else:
        base = pd.to_numeric(df.get("ep_next"), errors="coerce")
    base = base.fillna(pd.to_numeric(df.get("points_per_game"), errors="coerce").fillna(0.0))

    # minutes safety
    w = float(minutes_weight)
    minutes_prob = pd.to_numeric(df.get("chance_of_playing_next_round", 100), errors="coerce").fillna(100.0) / 100.0
    base_safe = base * ((1 - w) + w * minutes_prob)

    # sum per-GW with that week's team multiplier
    total = pd.Series(0.0, index=df.index)

    for k in range(1, horizon + 1):
        tm_k = team_multiplier_for_k(fixtures, start_event, k, rating=rating, elo_table=elo_table)
        this_gw = base_safe * df["team_id"].map(tm_k).fillna(1.0)
        total = total + this_gw

    out = df.copy()
    out["pred"] = total  # cumulative over horizon
    return out


# ------------------------- simulation engine -------------------------

def simulate_horizon(players_base: pd.DataFrame, fixtures: pd.DataFrame, start_event: int,
                     horizon: int, minutes_weight: float, formation, metric: str,
                     rating: str, elo_table: pd.DataFrame | None,
                     reopt_squad: bool) -> dict:
    """
    Simulate each GW: build per-GW player predictions, choose squad (fixed or reopt),
    pick XI + captain, and sum XI returns across the horizon.

    Returns:
      - per_gw: DataFrame with xi, captain, gw_points per offset
      - total_normal: float
      - fixed_squad: bool
      - squad: the fixed 15 (if fixed_squad True), else None
      - squads_by_gw: list of 15-player DataFrames (one per GW) if reopt_squad True
    """
    total = 0.0
    rows = []
    squad_cached = None
    bench_cached = None
    last_squad = None
    squads_by_gw: list[pd.DataFrame] = []

    for k in range(1, horizon + 1):
        tm_k = team_multiplier_for_k(fixtures, start_event, k, rating=rating, elo_table=elo_table)
        gw_players = per_gw_pred(players_base, metric=metric, minutes_weight=minutes_weight, tm=tm_k)

        if reopt_squad or squad_cached is None:
            squad, _ = optimize_squad(gw_players)
        else:
            # reuse fixed squad but update its per-GW predictions by merging ids
            squad = gw_players.merge(squad_cached[["id"]], on="id", how="inner")

        # keep a copy of the 15 for this GW (for display later)
        squads_by_gw.append(
            squad[["web_name", "position", "team_short", "price", "pred", "id"]]
            .sort_values(["position", "team_short", "web_name"])
            .assign(gw_offset=k)
        )

        xi, _ = pick_starting_xi(squad, formation=formation, minutes_weight=minutes_weight)
        xi = choose_captain_vice(xi)

        xi_pred = float(pd.to_numeric(xi["pred"], errors="coerce").fillna(0.0).sum())
        cap_pred = float(pd.to_numeric(xi.loc[xi["is_captain"], "pred"], errors="coerce").fillna(0.0).sum())

        gw_points = xi_pred + cap_pred  # normal captain rules (+1x)
        rows.append({
            "gw_offset": k,
            "xi": xi_pred,
            "captain": cap_pred,
            "gw_points": gw_points,
            "note": "normal",
        })

        # cache fixed squad after first loop if not re-optimizing
        if not reopt_squad and squad_cached is None:
            squad_cached = squad.copy()
        last_squad = squad.copy()
        total += gw_points

    ret_squad = squad_cached if squad_cached is not None else last_squad
    return {
        "per_gw": pd.DataFrame(rows),
        "total_normal": total,
        "fixed_squad": (not reopt_squad),
        "squad": ret_squad if (not reopt_squad) else None,
        "squads_by_gw": squads_by_gw if reopt_squad else [],
    }


# ------------------------- main CLI -------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", type=str, default=None, help="Snapshot date (default: latest in data/storage/raw)")
    ap.add_argument("--budget", type=float, default=100.0)
    ap.add_argument("--horizon", type=int, default=3)
    ap.add_argument("--minutes-weight", type=float, default=0.25, help="0..1 minutes safety weight")
    ap.add_argument("--formation", type=str, default="", help="e.g., 3-5-2; leave blank for auto")
    ap.add_argument("--metric", type=str, default="ep", choices=["ep", "ml", "cum"],
                    help="ep (ep_next), ml (models/artifacts/pred_next.csv), cum (season total; non-sim only)")
    ap.add_argument("--rating", type=str, default="xgelo", choices=["xgelo", "fpl"],
                    help="Team multipliers source (xgelo if available, else fpl)")
    ap.add_argument("--simulate-xi", action="store_true", help="Simulate per-GW XIs and sum across horizon")
    ap.add_argument("--reopt-squad", action="store_true", help="Re-optimize the 15-man squad each GW during simulation")
    ap.add_argument("--triple-captain", action="store_true")
    ap.add_argument("--bench-boost", action="store_true")
    ap.add_argument("--chip-week", type=int, default=0, help="Apply chip(s) on this GW offset (1..H). 0=none")
    args = ap.parse_args()

    # Resolve date and core inputs
    date = args.date or latest_snapshot_date()
    events = load_events_df(date)
    fixtures = load_fixtures_df(date)
    start_event = current_or_next_event_id(events)
    if start_event is None:
        print("No current/next event found.")
        return

    # Base player table
    players_base = build_players_table(date)
    formation = parse_formation(args.formation)

    # Ratings table (if xgelo chosen and available)
    elo_table = None
    if args.rating == "xgelo" and HAS_XGELO:
        try:
            elo_table = run_xg_elo(fixtures, use_xg=True)
        except Exception:
            elo_table = None

    # --- Simulation path: sum per-GW XI returns (fixed squad by default) ---
    if args.simulate_xi:
        sim = simulate_horizon(
            players_base, fixtures, start_event=start_event,
            horizon=args.horizon, minutes_weight=args.minutes_weight,
            formation=formation, metric=args.metric,
            rating=args.rating, elo_table=elo_table,
            reopt_squad=args.reopt_squad,
        )

        df = sim["per_gw"].copy()
        total = sim["total_normal"]

        # Optional chips on a specific week (recompute that week’s row with chip logic)
        if args.chip_week and 1 <= args.chip_week <= args.horizon:
            k = args.chip_week
            tm_k = team_multiplier_for_k(fixtures, start_event, k, rating=args.rating, elo_table=elo_table)
            gw_players = per_gw_pred(players_base, metric=args.metric, minutes_weight=args.minutes_weight, tm=tm_k)

            if sim["fixed_squad"]:
                squad = gw_players.merge(sim["squad"][["id"]], on="id", how="inner")
            else:
                squad, _ = optimize_squad(gw_players)

            xi, _ = pick_starting_xi(squad, formation=formation, minutes_weight=args.minutes_weight)
            xi = choose_captain_vice(xi)
            bench = make_bench_order(squad, xi["id"].tolist())

            base_points = float(pd.to_numeric(xi["pred"], errors="coerce").fillna(0.0).sum())
            cap = float(pd.to_numeric(xi.loc[xi["is_captain"], "pred"], errors="coerce").fillna(0.0).sum())
            bench_pts = float(pd.to_numeric(bench.get("pred", 0), errors="coerce").fillna(0.0).sum())
            normal = base_points + cap

            gw_points = normal
            note_parts = []
            if args.triple_captain:
                gw_points = gw_points + cap  # TC adds +1x captain
                note_parts.append("TC")
            if args.bench_boost:
                gw_points = gw_points + bench_pts
                note_parts.append("BB")

            total = total - df.loc[df["gw_offset"] == k, "gw_points"].item() + gw_points
            df.loc[df["gw_offset"] == k, ["gw_points", "note"]] = [gw_points, "+".join(note_parts) if note_parts else "normal"]

        print(f"\n=== Per-GW simulation over next {args.horizon} GWs (rating={args.rating}, metric={args.metric}) ===")
        pd.options.display.float_format = lambda x: f"{x:.2f}"
        print(df.to_string(index=False))
        print(f"\nTotal simulated XI points (normal captain each GW): {total:.2f}")

        # Show the squad(s)
        if sim["fixed_squad"]:
            print("\n=== Fixed 15-man squad used for all weeks ===")
            sq = sim["squad"][["web_name","position","team_short","price","pred"]].copy()
            print(sq.sort_values(["position","team_short","web_name"]).to_string(index=False))
        else:
            print("\n=== Re-optimized 15-man squads by week ===")
            for squad_gw in sim["squads_by_gw"]:
                k = int(squad_gw["gw_offset"].iloc[0])
                print(f"\n-- GW offset +{k} squad --")
                print(squad_gw[["web_name","position","team_short","price","pred"]].to_string(index=False))
        return

    # --- Non-simulation path: EXACT cumulative for a fixed squad across horizon ---
    players = cumulative_pred_over_horizon(
        players_base, fixtures, start_event=start_event,
        horizon=args.horizon, metric=args.metric, minutes_weight=args.minutes_weight,
        rating=args.rating, elo_table=elo_table
    )

    squad, _ = optimize_squad(players, budget=args.budget)
    xi, _ = pick_starting_xi(squad, formation=formation, minutes_weight=args.minutes_weight)

    print(f"\n=== Optimized 15-man squad (EXACT cumulative over next {args.horizon} GWs) "
          f"(rating={args.rating}, metric={args.metric}) ===")
    print(squad[["web_name", "position", "team_short", "price", "pred"]].to_string(index=False))
    print(f"\nTotals (15): cost={squad['price'].sum():.1f} | cumulative_pred={squad['pred'].sum():.2f}")

    print(f"\n=== Starting XI (from that fixed squad) ===")
    print(xi[["web_name", "position", "team_short", "price", "pred"]].to_string(index=False))
    print("Note: 'pred' shown above is each player's cumulative over the horizon, from the fixed squad.")


if __name__ == "__main__":
    main()
