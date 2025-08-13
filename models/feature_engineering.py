# fpl_manager/models/feature_engineering.py
from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import dataclass, field

DIFF_MULT = {1: 1.18, 2: 1.08, 3: 1.00, 4: 0.92, 5: 0.85}

_R_STAT_COLS = [
    "minutes","xg","xa","shots","key_passes","xg_chain","xg_buildup","cbt","fpl_points_base"
]

@dataclass
class RollingCfg:
    windows: list[int] = field(default_factory=lambda: [3,5,8])
    ema_spans: list[int] = field(default_factory=lambda: [3,5,10])
    min_minutes: int = 60      # minimum minutes for a match to count
    min_obs: int = 2           # need at least N past matches

def _safe_div(a, b):
    return np.where(b == 0, 0.0, a / b)

def add_per90(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in _R_STAT_COLS:
        if c == "minutes":
            continue
        if "minutes" in df.columns:
            df[f"{c}_p90"] = _safe_div(df[c], df["minutes"]) * 90.0
    return df

def add_player_rollups(events: pd.DataFrame, cfg: RollingCfg = RollingCfg()) -> pd.DataFrame:
    """
    events: per-player per-GW (or per-match) with columns:
      ['season','gw','player_id','team_id','opponent_team_id','was_home', *_R_STAT_COLS]
    Produces rolling mean and EMA features (raw + per90), suffixes: _r{w}, _ema{span}
    """
    df = events.sort_values(["player_id","season","gw"]).copy()

    # Filter low-minute rows for rolling calcs (but keep originals for joins)
    inc = (df["minutes"] >= cfg.min_minutes).astype(int)

    # per90 base
    df = add_per90(df)

    def _roll(g: pd.DataFrame) -> pd.DataFrame:
        g = g.copy()
        for w in cfg.windows:
            win = g.where(inc.loc[g.index].astype(bool)).rolling(window=w, min_periods=cfg.min_obs)
            for c in [x for x in g.columns if x.endswith("_p90") or x in _R_STAT_COLS]:
                g[f"{c}_r{w}"] = win[c].mean()
        for s in cfg.ema_spans:
            for c in [x for x in g.columns if x.endswith("_p90") or x in _R_STAT_COLS]:
                g[f"{c}_ema{s}"] = g[c].ewm(span=s, adjust=False, min_periods=cfg.min_obs).mean()
        return g

    df = df.groupby("player_id", group_keys=False).apply(_roll)

    # handy consolidated “form” signals
    if "xg_p90_ema5" in df.columns and "xa_p90_ema5" in df.columns:
        df["xgi_p90_ema5"] = df["xg_p90_ema5"] + df["xa_p90_ema5"]
    if "shots_p90_ema5" in df.columns and "key_passes_p90_ema5" in df.columns:
        df["shkp_p90_ema5"] = df["shots_p90_ema5"] + df["key_passes_p90_ema5"]

    return df

def build_team_opponent_profiles(events: pd.DataFrame) -> pd.DataFrame:
    """
    Build opponent offensive/defensive profiles from historical per-match outputs.
    Returns per-team, per-season rolling defensive stats we can join onto future fixtures.
    """
    df = events.copy()
    # concede-oriented features from the perspective of the opponent
    conceded = df.groupby(["season","opponent_team_id","gw"], as_index=False).agg(
        opp_xg_conceded=("xg","sum"),
        opp_xa_conceded=("xa","sum"),
        opp_shots_conceded=("shots","sum"),
        opp_key_passes_conceded=("key_passes","sum"),
        opp_goals_conceded=("goals","sum") if "goals" in df.columns else ("xg","sum"),
        opp_minutes=("minutes","sum"),
    ).rename(columns={"opponent_team_id":"team_id"})
    conceded = conceded.sort_values(["team_id","season","gw"])
    # simple rolling opponent strength (defensive)
    for w in (3,5,8):
        conceded[f"opp_xg_conceded_r{w}"] = conceded.groupby("team_id")["opp_xg_conceded"]\
            .rolling(w, min_periods=2).mean().reset_index(level=0, drop=True)
    for s in (3,5,10):
        conceded[f"opp_xg_conceded_ema{s}"] = conceded.groupby("team_id")["opp_xg_conceded"]\
            .ewm(span=s, adjust=False, min_periods=2).mean().reset_index(level=0, drop=True)
    return conceded

def merge_fixture_strength(player_rows: pd.DataFrame,
                           fixtures: pd.DataFrame,
                           xgelo: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    For each player row, attach fixture difficulty proxies and (optional) xG-Elo multipliers.
    `fixtures` must map (season, gw, team_id) -> (opp_team_id, was_home, fdr (optional)).
    `xgelo` expected columns: ['season','team_id','atk_mult','def_mult'] (normalized ~1.0)
    """
    df = player_rows.copy()
    # ensure we have team_id, opponent_team_id, was_home for each row
    base = fixtures[["season","gw","team_id","opponent_team_id","was_home"]].drop_duplicates()
    df = df.merge(base, on=["season","gw","team_id"], how="left", suffixes=("",""))
    if xgelo is not None and not xgelo.empty:
        df = df.merge(xgelo.rename(columns={
            "team_id":"team_id",
            "atk_mult":"team_atk_mult",
            "def_mult":"team_def_mult"
        }), on=["season","team_id"], how="left")
        df = df.merge(xgelo.rename(columns={
            "team_id":"opponent_team_id",
            "atk_mult":"opp_atk_mult",
            "def_mult":"opp_def_mult"
        }), on=["season","opponent_team_id"], how="left")
        # combined fixture multipliers (player’s scoring facing opp defense; concede facing opp attack)
        df["fixture_attack_mult"] = df["team_atk_mult"] * (1.0/df["opp_def_mult"])
        df["fixture_defense_mult"] = df["team_def_mult"] * (1.0/df["opp_atk_mult"])
    # fallback if NaNs
    for c in ("team_atk_mult","team_def_mult","opp_atk_mult","opp_def_mult",
              "fixture_attack_mult","fixture_defense_mult"):
        if c in df.columns:
            df[c] = df[c].fillna(1.0)
    return df


def add_cbit_cols(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure we have per-match Clearances, Blocks, Interceptions, Tackles.
    If missing in your source, they default to 0 so the pipeline still runs.
    Expects one row per appearance.
    """
    out = df.copy()
    for col in ["clearances", "blocks", "interceptions", "tackles"]:
        if col not in out.columns:
            out[col] = 0.0
        else:
            out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0)
    out["cbit"] = out["clearances"] + out["blocks"] + out["interceptions"] + out["tackles"]
    out["cbit_bonus2_flag"] = (out["cbit"] >= 10).astype(int)  # 1 if earns the +2
    return out

def add_cbit_rolling(out: pd.DataFrame, windows=(3,5,8)) -> pd.DataFrame:
    """
    Add rolling means of CBI+T per player (shifted so they don't leak the current match).
    """
    out = out.sort_values(["element","kickoff_time"]).copy()
    for w in windows:
        out[f"r{w}_cbit"] = (
            out.groupby("element")["cbit"]
               .transform(lambda s: s.shift().rolling(w, min_periods=1).mean())
               .fillna(0.0)
        )
    # simple per90 proxy if minutes provided
    if "minutes" in out.columns:
        m = pd.to_numeric(out["minutes"], errors="coerce").fillna(0.0).replace(0, np.nan)
        out["cbit_per90"] = (out["cbit"] / m * 90.0).fillna(0.0)
    else:
        out["cbit_per90"] = 0.0
    return out
