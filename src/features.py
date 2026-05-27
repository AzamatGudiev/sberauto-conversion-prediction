"""
Feature engineering pipeline for СберАвтоподписка conversion prediction.
Reads raw ga_sessions.csv + ga_hits.csv and produces a model-ready DataFrame.
"""

from __future__ import annotations

import os
import pandas as pd
import numpy as np
from pathlib import Path

# ── Target events ─────────────────────────────────────────────────────────────
# Events that represent a user leaving an application / ordering a call / opening dialog
TARGET_EVENTS = {
    "sub_submit_success",
    "sub_car_claim_submit_click",
    "sub_callback_submit_click",
    "sub_car_request_submit_click",
    "sub_open_dialog_click",
    "sub_custom_question_submit_click",
    "greenday_sub_submit_success",
    "greenday_sub_callback_submit_click",
    "greenday_get_gift",
    "greenday_get_discount",
    "user gave contacts during chat",
    "callback requested",
    "form_request_call_sent",
}

DATA_DIR = Path(__file__).parent.parent


# ── UTM organic definition ────────────────────────────────────────────────────
ORGANIC_MEDIUMS = {"organic", "referral", "(none)"}


def load_sessions(path: str | Path | None = None) -> pd.DataFrame:
    path = path or DATA_DIR / "ga_sessions.csv"
    dtypes = {
        "session_id": str,
        "client_id": str,
        "visit_date": str,
        "visit_time": str,
        "visit_number": "Int32",
        "utm_source": str,
        "utm_medium": str,
        "utm_campaign": str,
        "utm_adcontent": str,
        "utm_keyword": str,
        "device_category": str,
        "device_os": str,
        "device_brand": str,
        "device_model": str,
        "device_screen_resolution": str,
        "device_browser": str,
        "geo_country": str,
        "geo_city": str,
    }
    df = pd.read_csv(path, dtype=dtypes)
    print(f"Sessions loaded: {len(df):,} rows")
    return df


def load_hits_target_flags(path: str | Path | None = None,
                             chunksize: int = 500_000) -> pd.DataFrame:
    """
    Reads hits in chunks and returns a DataFrame with:
      session_id | target (1 if any target event fired) | hit_count | unique_pages | session_duration_s
    """
    path = path or DATA_DIR / "ga_hits.csv"

    agg: dict[str, dict] = {}  # session_id -> dict of aggregates

    for chunk in pd.read_csv(
        path,
        usecols=["session_id", "hit_time", "hit_number", "hit_page_path",
                 "event_action"],
        dtype={"session_id": str, "hit_page_path": str, "event_action": str},
        chunksize=chunksize,
    ):
        chunk["hit_time"] = pd.to_numeric(chunk["hit_time"], errors="coerce")

        for sid, grp in chunk.groupby("session_id"):
            rec = agg.setdefault(sid, {
                "target": 0,
                "hit_count": 0,
                "unique_pages": set(),
                "t_min": np.inf,
                "t_max": -np.inf,
            })
            rec["hit_count"] += len(grp)
            rec["unique_pages"].update(grp["hit_page_path"].dropna().tolist())

            valid_t = grp["hit_time"].dropna()
            if len(valid_t):
                rec["t_min"] = min(rec["t_min"], valid_t.min())
                rec["t_max"] = max(rec["t_max"], valid_t.max())

            if not rec["target"]:
                if grp["event_action"].isin(TARGET_EVENTS).any():
                    rec["target"] = 1

    records = []
    for sid, rec in agg.items():
        duration = (rec["t_max"] - rec["t_min"]) if rec["t_max"] > rec["t_min"] else 0
        records.append({
            "session_id": sid,
            "target": rec["target"],
            "hit_count": rec["hit_count"],
            "unique_pages": len(rec["unique_pages"]),
            "session_duration_s": duration,
        })

    df = pd.DataFrame(records)
    print(f"Hits aggregated: {len(df):,} sessions, "
          f"conversions: {df['target'].sum():,} ({df['target'].mean():.2%})")
    return df


def build_features(sessions: pd.DataFrame,
                   hits_agg: pd.DataFrame) -> pd.DataFrame:
    """
    Merge sessions + hits aggregates and engineer features.
    Returns model-ready DataFrame (no session_id column).
    """
    df = sessions.merge(hits_agg, on="session_id", how="inner")

    # ── Temporal features ────────────────────────────────────────────────────
    dt = pd.to_datetime(df["visit_date"] + " " + df["visit_time"],
                        errors="coerce")
    df["hour"]        = dt.dt.hour.astype("Int8")
    df["day_of_week"] = dt.dt.dayofweek.astype("Int8")   # 0=Mon, 6=Sun
    df["is_weekend"]  = (df["day_of_week"] >= 5).astype("int8")

    # ── Traffic source ───────────────────────────────────────────────────────
    df["is_organic"]  = df["utm_medium"].str.lower().isin(ORGANIC_MEDIUMS).astype("int8")
    df["is_paid"]     = (~df["utm_medium"].str.lower().isin(ORGANIC_MEDIUMS)).astype("int8")

    # ── Geo ──────────────────────────────────────────────────────────────────
    df["is_moscow"]   = (df["geo_city"].str.lower() == "moscow").astype("int8")
    df["is_russia"]   = (df["geo_country"].str.lower() == "russia").astype("int8")

    # ── Device ───────────────────────────────────────────────────────────────
    df["is_mobile"]   = (df["device_category"].str.lower() == "mobile").astype("int8")
    df["is_desktop"]  = (df["device_category"].str.lower() == "desktop").astype("int8")
    df["is_tablet"]   = (df["device_category"].str.lower() == "tablet").astype("int8")
    df["is_android"]  = df["device_os"].str.lower().str.contains("android", na=False).astype("int8")
    df["is_ios"]      = df["device_os"].str.lower().str.contains("ios", na=False).astype("int8")

    # ── Session behaviour ────────────────────────────────────────────────────
    df["log_hit_count"]    = np.log1p(df["hit_count"])
    df["log_duration"]     = np.log1p(df["session_duration_s"])
    df["log_unique_pages"] = np.log1p(df["unique_pages"])
    df["is_returning"]     = (df["visit_number"] > 1).astype("int8")

    # ── Categorical encoding ─────────────────────────────────────────────────
    for col in ["utm_source", "utm_medium", "device_category",
                "device_browser", "geo_city"]:
        df[col] = df[col].fillna("(unknown)").astype("category")

    # ── Drop raw columns not needed for model ────────────────────────────────
    drop_cols = [
        "session_id", "client_id", "visit_date", "visit_time",
        "utm_campaign", "utm_adcontent", "utm_keyword",
        "device_brand", "device_model", "device_screen_resolution",
        "device_os", "geo_country",
    ]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    print(f"Feature matrix: {df.shape}, target rate: {df['target'].mean():.3%}")
    return df


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c != "target"]
