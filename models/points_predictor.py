# fpl_manager/models/points_predictor.py
from __future__ import annotations
import os
import glob
import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error
import joblib

# Enhanced feature engineering utilities
from models.feature_engineering import (
    rolling_feats,
    attach_next_fixture_meta,
    add_cbit_cols,
    add_cbit_rolling,
)

# Path where raw snapshots live
RAW_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "storage", "raw"))

@dataclass
class TrainResult:
    model_path: str
    n_samples: int
    mae_cv: Optional[float]

# ------------------------------- IO helpers ---------------------------------

def _read_json(path: str) -> Any:
    with open(path, "r") as f:
        return json.load(f)

def _load_element_histories_rows(date: str) -> pd.DataFrame:
    """
    Build a per-appearance table from element-summary files for the given snapshot date.
    Returns columns: element, team_id (best-effort), kickoff_time, round, total_points,
                     minutes, goals_scored, assists, clean_sheets, was_home, and any
                     C/B/I/T columns if present (else omitted; added later as zeros).
    """
    from data.loader import load_players_df
    players = load_players_df(date)

    # Quick id -> team map fallback (some history rows may not contain team)
    id_to_team = players.set_index("id")["team"]

    paths = glob.glob(os.path.join(RAW_DIR, date, "elements", "*.json"))
    rows: List[Dict[str, Any]] = []
    for p in paths:
        try:
            obj = _read_json(p)
        except Exception:
            continue

        pid = obj.get("id") or (obj.get("history_past") or [{}])[-1].get("element")
        if pid is None:
            continue
        pid = int(pid)

        hist = obj.get("history") or []
        for g in hist:
            team_guess = g.get("team", None)
            if team_guess is None:
                # fallback: use players table
                team_guess = int(id_to_team.get(pid, 0))
            rows.append({
                "element": pid,
                "team_id": int(team_guess) if team_guess is not None else 0,
                "kickoff_time": g.get("kickoff_time"),
                "round": g.get("round"),
                "total_points": g.get("total_points", 0.0),
                "minutes": g.get("minutes", 0.0),
                "goals_scored": g.get("goals_scored", 0.0),
                "assists": g.get("assists", 0.0),
                "clean_sheets": g.get("clean_sheets", 0.0),
                "was_home": 1 if g.get("was_home") else 0,
                # If your source already has these, keep them; add_cbit_cols() will fill missing
                "clearances": g.get("clearances"),
                "blocks": g.get("blocks"),
                "interceptions": g.get("interceptions"),
                "tackles": g.get("tackles"),
            })
    df = pd.DataFrame(rows)
    return df

# ------------------------------ Training set --------------------------------

def build_training_table_enhanced(date: str, lookback_windows=(3, 5, 8)) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, List[str]]:
    """
    Build rows to predict NEXT match points (with CBI+T bonus baked in) from:
      - rolling performance features (points/min/goals/assists/CS)
      - rolling CBI+T features (r3/r5/r8_cbit, cbit_per90)
      - opponent/fixture meta (next opp strength & difficulty, home/away)
      - simple controls (position, price)

    Returns:
      idx_df (element, round), X (features), y (target_next_with_bonus), feat_cols
    """
    from data.loader import load_players_df, load_fixtures_df, load_teams_df

    players = load_players_df(date)
    fixtures = load_fixtures_df(date)
    teams = load_teams_df(date)

    # 1) Base per-appearance table
    hist = _load_element_histories_rows(date)
    if hist.empty:
        raise RuntimeError("No per-appearance history found; fetch element summaries later in the season.")

    # 2) Add CBI+T and rolling CBI+T (shifted)
    hist = add_cbit_cols(hist)
    hist = add_cbit_rolling(hist, windows=lookback_windows)

    # 3) Generic rolling form features (points/min/goals/assists/CS + exp form inside rolling_feats)
    hist = rolling_feats(hist, windows=lookback_windows)

    # 4) Attach next-fixture metadata & build target for next match
    hist = attach_next_fixture_meta(hist, fixtures, teams)

    # 5) Prepare final DF
    df = hist.dropna(subset=["target_next"]).copy().fillna(0.0)

    # Shift the bonus flag to align with the target_next (which is t+1)
    df["bonus_next2"] = df.groupby("element")["cbit_bonus2_flag"].shift(-1).fillna(0.0)
    df["target_next_with_bonus"] = df["target_next"] + 2.0 * df["bonus_next2"]

    # 6) Feature columns
    feat_cols: List[str] = []
    for w in lookback_windows:
        feat_cols += [f"r{w}_pts", f"r{w}_min", f"r{w}_g", f"r{w}_a", f"r{w}_cs"]
        feat_cols += [f"r{w}_cbit"]
    feat_cols += ["form_exp", "cbit_per90", "was_home", "opp_def_strength_next", "diff_mult_next"]

    # Simple controls from players table
    small = players[["id", "element_type", "now_cost"]].rename(columns={"id": "element"})
    df = df.merge(small, on="element", how="left")
    feat_cols += ["element_type", "now_cost"]

    # 7) Final matrices
    X = df[feat_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).values
    y = pd.to_numeric(df["target_next_with_bonus"], errors="coerce").fillna(0.0).values
    idx_df = df[["element", "round"]].copy()
    return idx_df, X, y, feat_cols

# --------------------------------- Train ------------------------------------

def train_ridge(date: str, model_dir: str = "models/artifacts", lookback: int = 5) -> TrainResult:
    """
    Train RidgeCV on enhanced features. Saves calibration (a,b) so
    final_pred = a * model_pred + b.
    """
    os.makedirs(model_dir, exist_ok=True)
    windows = tuple(sorted(set([3, lookback, 8])))

    idx, X, y, feats = build_training_table_enhanced(date, lookback_windows=windows)

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", RidgeCV(alphas=np.logspace(-3, 3, 13), cv=5)),
    ])
    pipe.fit(X, y)

    # Quick diagnostics + linear calibration
    pred_in = pipe.predict(X)
    mae = float(mean_absolute_error(y, pred_in))
    A = np.vstack([pred_in, np.ones_like(pred_in)]).T
    a, b = np.linalg.lstsq(A, y, rcond=None)[0]
    a, b = float(a), float(b)
    print(f"[train] samples={len(y)} MAE={mae:.3f} | calib y≈{a:.3f}*pred+{b:.3f} | feats={len(feats)}")

    path = os.path.join(model_dir, "predictor.pkl")
    joblib.dump(
        {"model": pipe, "features": feats, "lookback": windows, "calib": (a, b)},
        path
    )
    return TrainResult(model_path=path, n_samples=len(y), mae_cv=mae)

# --------------------------------- Load -------------------------------------

def load_model(model_path: str) -> dict:
    return joblib.load(model_path)

# -------------------------------- Predict -----------------------------------

def _build_feature_frame_from_players(players_df: pd.DataFrame, feat_names: List[str]) -> pd.DataFrame:
    """
    Build a safe feature frame for inference from the processed players table.
    We fill required columns with conservative proxies so the model can run even
    if detailed rolling per-match features aren't computed at predict time.
    """
    df = players_df.copy()

    # Initialize all features to 0.0 (neutral)
    Xdf = pd.DataFrame(index=df.index)
    for f in feat_names:
        Xdf[f] = 0.0

    # Reasonable proxies from season aggregates
    # Use 'form' and per-game rates as soft stand-ins for rolling means
    form = pd.to_numeric(df.get("form"), errors="coerce").fillna(0.0)
    ppg = pd.to_numeric(df.get("points_per_game"), errors="coerce").fillna(0.0)
    mins = pd.to_numeric(df.get("minutes"), errors="coerce").fillna(0.0)
    goals = pd.to_numeric(df.get("goals_scored"), errors="coerce").fillna(0.0)
    assists = pd.to_numeric(df.get("assists"), errors="coerce").fillna(0.0)
    cs = pd.to_numeric(df.get("clean_sheets"), errors="coerce").fillna(0.0)

    # Fill rolling proxies where present in features
    for w in (3, 5, 8):
        if f"r{w}_pts" in Xdf.columns: Xdf[f"r{w}_pts"] = form  # closer to short-term points
        if f"r{w}_min" in Xdf.columns: Xdf[f"r{w}_min"] = mins / max(w, 1)
        if f"r{w}_g"   in Xdf.columns: Xdf[f"r{w}_g"]   = goals / max((mins/90).replace(0, 1), 1.0)
        if f"r{w}_a"   in Xdf.columns: Xdf[f"r{w}_a"]   = assists / max((mins/90).replace(0, 1), 1.0)
        if f"r{w}_cs"  in Xdf.columns: Xdf[f"r{w}_cs"]  = cs / max(w, 1)
        if f"r{w}_cbit" in Xdf.columns: Xdf[f"r{w}_cbit"] = 0.0  # unless you supply real CBI+T histories

    if "form_exp" in Xdf.columns:
        Xdf["form_exp"] = form

    # CBI+T per90 – default 0 unless you add CBI+T data at inference time
    if "cbit_per90" in Xdf.columns:
        Xdf["cbit_per90"] = 0.0

    # Home/away & opponent strength next – unknown at aggregate predict stage: neutral defaults
    if "was_home" in Xdf.columns:
        Xdf["was_home"] = 0.5
    if "opp_def_strength_next" in Xdf.columns:
        Xdf["opp_def_strength_next"] = 0.0
    if "diff_mult_next" in Xdf.columns:
        Xdf["diff_mult_next"] = 1.0

    # Controls
    if "element_type" in Xdf.columns:
        Xdf["element_type"] = pd.to_numeric(df.get("element_type"), errors="coerce").fillna(0.0)
    if "now_cost" in Xdf.columns:
        Xdf["now_cost"] = pd.to_numeric(df.get("now_cost"), errors="coerce").fillna(0.0)

    return Xdf

def predict_next_points(players_df: pd.DataFrame, model_bundle: dict, team_multiplier: Optional[pd.Series] = None) -> pd.DataFrame:
    """
    Predict per-player **next-GW** points with the enhanced model.
    - Builds a robust feature matrix from the processed players table (proxies where needed)
    - Applies saved calibration (a, b)
    - Optionally scales by a per-team fixture multiplier (per-GW), normalized elsewhere

    Returns a copy of players_df with an added 'pred_ml' column.
    """
    feats = model_bundle["features"]
    model = model_bundle["model"]
    a, b = model_bundle.get("calib", (1.0, 0.0))

    Xdf = _build_feature_frame_from_players(players_df, feats)
    pred = model.predict(Xdf.values)
    pred = a * pred + b  # calibrated

    out = players_df.copy()
    out["pred_ml"] = pred

    if team_multiplier is not None:
        out["pred_ml"] = out["pred_ml"] * out["team_id"].map(team_multiplier).fillna(1.0)

    return out
