import pandas as pd
import numpy as np

SNAP_DATE = pd.Timestamp("2026-03-31")

NUMERIC_FEATURES = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days",
]

CATEGORICAL_FEATURES = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_features(subs_df: pd.DataFrame, rech_df: pd.DataFrame) -> pd.DataFrame:
    """Compute recharge features as of 2026-03-31 and join them onto subscribers."""
    df = subs_df.copy()
    rech = rech_df.copy()
    rech["recharge_date"] = pd.to_datetime(rech["recharge_date"])

    succ = rech[rech["status"] == "success"]
    fail = rech[rech["status"] == "failed"]

    n_succ = succ.groupby("subscriber_id").size().rename("n_success_6m")
    n_fail = fail.groupby("subscriber_id").size().rename("n_failed_6m")
    last_succ = succ.groupby("subscriber_id")["recharge_date"].max()
    recency = (SNAP_DATE - last_succ).dt.days.rename("recency_days")

    df = df.merge(n_succ, on="subscriber_id", how="left")
    df = df.merge(n_fail, on="subscriber_id", how="left")
    df = df.merge(recency, on="subscriber_id", how="left")

    df["n_success_6m"] = df["n_success_6m"].fillna(0).astype(int)
    df["n_failed_6m"] = df["n_failed_6m"].fillna(0).astype(int)
    # recency_days remains NaN when a subscriber has no successful recharge

    return df