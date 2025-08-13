"""
FPL optimizers using integer programming (PuLP).

- optimize_squad: pick a 15-player squad under budget (2GK/5DEF/5MID/3FWD, ≤3 per team)
- pick_starting_xi: pick a valid XI from a given squad (formation-aware)
- make_bench_order: simple bench ordering heuristic (GK, then 3 outfield)
"""

from __future__ import annotations
import pandas as pd
from typing import Iterable, List, Optional, Tuple, Dict

from pulp import LpProblem, LpMaximize, LpVariable, lpSum, LpBinary, PULP_CBC_CMD


DEFAULT_BUDGET = 100.0  # adjust to your live team value


def _ensure_pred_cost(df: pd.DataFrame) -> pd.DataFrame:
    if "ep_next" not in df.columns and "pred" not in df.columns:
        raise ValueError("DataFrame needs 'ep_next' or 'pred' column.")
    out = df.copy()
    if "pred" not in out.columns:
        out["pred"] = pd.to_numeric(out["ep_next"], errors="coerce").fillna(0.0)
    out["cost"] = pd.to_numeric(out["price"], errors="coerce").fillna(0.0)
    return out


def optimize_squad(
    players: pd.DataFrame,
    budget: float = DEFAULT_BUDGET,
    verbose: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Choose the best 15 under FPL constraints."""
    df = _ensure_pred_cost(players)

    x = {i: LpVariable(f"x_{int(pid)}", 0, 1, LpBinary) for i, pid in enumerate(df["id"])}
    prob = LpProblem("FPL_Squad_Selection", LpMaximize)

    # Objective
    prob += lpSum(x[i] * df.iloc[i]["pred"] for i in range(len(df)))

    # Budget
    prob += lpSum(x[i] * df.iloc[i]["cost"] for i in range(len(df))) <= budget

    # Squad size
    prob += lpSum(x.values()) == 15

    # Positions
    for pos, n in [("GK", 2), ("DEF", 5), ("MID", 5), ("FWD", 3)]:
        idx = [i for i in range(len(df)) if df.iloc[i]["position"] == pos]
        prob += lpSum(x[i] for i in idx) == n

    # Max 3 per team
    for team_id in df["team_id"].unique():
        idx = [i for i in range(len(df)) if df.iloc[i]["team_id"] == team_id]
        prob += lpSum(x[i] for i in idx) <= 3

    solver = PULP_CBC_CMD(msg=verbose)
    prob.solve(solver)

    chosen = [int(v.value()) == 1 for v in x.values()]
    squad = df.loc[chosen].copy().sort_values(["position", "team_short", "web_name"])
    squad["cost"] = squad["cost"].round(1)
    squad["pred"] = squad["pred"].round(2)
    meta = {"total_cost": float(squad["cost"].sum()),
            "total_pred": float(squad["pred"].sum())}
    return squad, meta


def pick_starting_xi(
    squad: pd.DataFrame,
    formation: Optional[Tuple[int, int, int]] = None,  # (DEF, MID, FWD)
    verbose: bool = False,
    minutes_weight: float = 0.25,  # 0..1: how much to reward higher minutes chance
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """
    Pick starting XI from a 15-man squad (must include exactly 1 GK).

    Risk-aware objective:
      score = pred * (1 - minutes_weight) + pred * (minutes_prob/100) * minutes_weight
            = pred * [ (1 - w) + w * minutes_prob/100 ]
    Set minutes_weight=0 for classic behavior.
    """
    df = _ensure_pred_cost(squad)
    # minutes probability (fallback 100 if missing)
    minprob = pd.to_numeric(df.get("chance_of_playing_next_round", 100), errors="coerce").fillna(100)
    w = float(minutes_weight)
    # risk-adjusted utility per player
    df["_util"] = pd.to_numeric(df["pred"], errors="coerce").fillna(0.0) * ((1 - w) + w * (minprob / 100.0))

    y = {i: LpVariable(f"y_{int(pid)}", 0, 1, LpBinary) for i, pid in enumerate(df["id"])}
    prob = LpProblem("FPL_XI_Selection", LpMaximize)

    # Objective: maximize risk-adjusted utility
    prob += lpSum(y[i] * df.iloc[i]["_util"] for i in range(len(df)))

    # XI size
    prob += lpSum(y.values()) == 11

    # 1 GK
    gk_idx = [i for i in range(len(df)) if df.iloc[i]["position"] == "GK"]
    prob += lpSum(y[i] for i in gk_idx) == 1

    # Position counts
    def_idx = [i for i in range(len(df)) if df.iloc[i]["position"] == "DEF"]
    mid_idx = [i for i in range(len(df)) if df.iloc[i]["position"] == "MID"]
    fwd_idx = [i for i in range(len(df)) if df.iloc[i]["position"] == "FWD"]

    if formation is None:
        prob += lpSum(y[i] for i in def_idx) >= 3
        prob += lpSum(y[i] for i in mid_idx) >= 2
        prob += lpSum(y[i] for i in fwd_idx) >= 1
    else:
        d, m, f = formation
        prob += lpSum(y[i] for i in def_idx) == d
        prob += lpSum(y[i] for i in mid_idx) == m
        prob += lpSum(y[i] for i in fwd_idx) == f

    solver = PULP_CBC_CMD(msg=verbose)
    prob.solve(solver)

    chosen = [int(v.value()) == 1 for v in y.values()]
    xi = df.loc[chosen].copy().sort_values(["position", "team_short", "web_name"])
    xi["pred"] = pd.to_numeric(xi["pred"], errors="coerce").fillna(0.0).round(2)
    xi["_util"] = xi["_util"].round(3)
    meta = {"xi_pred_no_chips": float(xi["pred"].sum()),
            "xi_util": float(xi["_util"].sum()),
            "minutes_weight": minutes_weight}
    return xi, meta



def make_bench_order(
    squad: pd.DataFrame,
    xi_ids: Iterable[int],
) -> pd.DataFrame:
    """
    Create bench order: GK on bench + three outfield subs ordered by usefulness.
    Heuristic:
      - Bench GK = the GK not in XI
      - Outfield subs sorted by (availability, predicted points asc, price asc)
      - 'Available' preferred; injured/suspended last if status_text exists
    """
    df = squad.copy()
    xi_ids = set(xi_ids)
    on_bench = df[~df["id"].isin(xi_ids)].copy()

    # Bench GK first
    bench_gk = on_bench[on_bench["position"] == "GK"].copy()
    if len(bench_gk) != 1:
        # fallback: pick any GK in squad not in XI
        bench_gk = df[(df["position"] == "GK") & (~df["id"].isin(xi_ids))].head(1).copy()

    # Outfield bench (3)
    outfield = on_bench[on_bench["position"] != "GK"].copy()

    # Availability score: lower is worse -> sort by (unavailable first)
    def avail_score(row):
        txt = str(row.get("status_text", "")).lower()
        if "injur" in txt or "suspend" in txt or "unavail" in txt:
            return 2
        if "doubt" in txt or row.get("chance_of_playing_next_round", 100) < 75:
            return 1
        return 0

    outfield = outfield.assign(
        _avail=outfield.apply(avail_score, axis=1),
        _pred=pd.to_numeric(outfield.get("pred", outfield.get("ep_next", 0)), errors="coerce").fillna(0.0),
        _price=pd.to_numeric(outfield["price"], errors="coerce").fillna(0.0),
    ).sort_values(["_avail", "_pred", "_price"], ascending=[True, True, True]).head(3)

    # Assemble bench: GK, Sub1, Sub2, Sub3
    bench = pd.concat([bench_gk, outfield], ignore_index=True)
    bench = bench.assign(bench_slot=["GK Bench", "Sub 1", "Sub 2", "Sub 3"][: len(bench)])
    return bench[["bench_slot", "id", "web_name", "position", "team_short", "price", "pred"]]

# --- Captain/Vice & Chip-aware scoring ---------------------------------------

from pulp import LpStatus  # reuse existing import style

def choose_captain_vice(xi: pd.DataFrame) -> pd.DataFrame:
    """
    Pick captain (C) and vice (VC) from a starting XI.
    Heuristic:
      - Highest predicted points = captain
      - Second-highest = vice
      - If 'chance_of_playing_next_round' exists, break ties in favor of higher minutes chance.
    Returns XI with added columns: is_captain, is_vice, armband
    """
    df = xi.copy()
    df["_pred"] = pd.to_numeric(df.get("pred", df.get("ep_next", 0)), errors="coerce").fillna(0.0)
    df["_minprob"] = pd.to_numeric(df.get("chance_of_playing_next_round", 100), errors="coerce").fillna(100)

    df = df.sort_values(["_pred", "_minprob", "price"], ascending=[False, False, False])
    df["is_captain"] = False
    df["is_vice"] = False
    if not df.empty:
        df.iloc[0, df.columns.get_loc("is_captain")] = True
    if len(df) > 1:
        df.iloc[1, df.columns.get_loc("is_vice")] = True

    def badge(row):
        if row["is_captain"]:
            return "C"
        if row["is_vice"]:
            return "VC"
        return ""
    df["armband"] = df.apply(badge, axis=1)
    return df.drop(columns=["_pred", "_minprob"])


def xi_points_with_chips(
    xi_with_armband: pd.DataFrame,
    bench: pd.DataFrame | None = None,
    triple_captain: bool = False,
    bench_boost: bool = False,
) -> float:
    """
    Compute expected points for the XI given chips:
      - Triple Captain: captain gets 3x (vs 2x normally)
      - Bench Boost: bench players' predicted points are included
    """
    df = xi_with_armband.copy()
    df["_pred"] = pd.to_numeric(df.get("pred", df.get("ep_next", 0)), errors="coerce").fillna(0.0)

    # Base: sum of XI predictions
    xi_total = float(df["_pred"].sum())

    # Captain multiplier
    cap_pred = float(df.loc[df["is_captain"], "_pred"].sum())  # should be exactly one
    if triple_captain:
        # Replace 1x for captain with 3x => add +2x captain
        xi_total += 2.0 * cap_pred
    else:
        # Normal captain: +1x captain (since they already counted once)
        xi_total += 1.0 * cap_pred

    # Vice has no multiplier unless captain doesn't play — we ignore contingencies here.

    # Bench Boost adds bench players' points
    if bench_boost and bench is not None and len(bench):
        bench_pred = pd.to_numeric(bench.get("pred", bench.get("ep_next", 0)), errors="coerce").fillna(0.0)
        xi_total += float(bench_pred.sum())

    return xi_total


def optimize_full_lineup(
    players: pd.DataFrame,
    budget: float = DEFAULT_BUDGET,
    horizon: int = 3,
    formation: tuple[int, int, int] | None = None,
    triple_captain: bool = False,
    bench_boost: bool = False,
    minutes_weight: float = 0.25,
    verbose: bool = False,
) -> dict:
    """
    Convenience wrapper:
      - Build best 15-man squad
      - Pick best XI (respecting formation if given; else auto-valid)
      - Choose captain/vice
      - Order bench
      - Compute expected points with chips
    Returns dict with squad, xi, bench, meta.
    """
    squad, squad_meta = optimize_squad(players, budget=budget, verbose=verbose)
    xi, xi_meta = pick_starting_xi(squad, formation=formation, verbose=verbose)
    xi_with_armband = choose_captain_vice(xi)
    bench = make_bench_order(squad, xi_with_armband["id"].tolist())

    total_points = xi_points_with_chips(
        xi_with_armband,
        bench=bench,
        triple_captain=triple_captain,
        bench_boost=bench_boost,
    )

    meta = {
        "budget": budget,
        "formation": formation if formation else "auto",
        "triple_captain": triple_captain,
        "bench_boost": bench_boost,
        "squad_total_pred": squad_meta["total_pred"],
        "xi_pred": xi_meta["xi_pred_no_chips"],
        "xi_pred_no_chips": xi_meta["xi_pred_no_chips"],
        "xi_util": xi_meta["xi_util"],
        "minutes_weight": minutes_weight,
        "expected_points_with_chips": total_points,
    }

    return {
        "squad": squad,
        "xi": xi_with_armband,
        "bench": bench,
        "meta": meta,
    }
