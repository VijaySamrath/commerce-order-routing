"""One place that turns a (order, warehouse, carrier) candidate into model features.
Used for training AND for live scoring, so train/serve skew cannot happen."""
import pandas as pd

FEATURES = ["dist_km", "weight_kg", "qty", "hour", "dow", "backlog",
            "is_express_order", "is_express_carrier", "wh_DAL", "wh_EWR", "wh_RNO"]


def featurize(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["dist_km"] = df["dist_km"]
    out["weight_kg"] = df["weight_kg"]
    out["qty"] = df["qty"]
    out["hour"] = df["hour"]
    out["dow"] = df["dow"]
    out["backlog"] = df["backlog"]
    out["is_express_order"] = (df["priority"] == "express").astype(int)
    out["is_express_carrier"] = (df["carrier"] == "express").astype(int)
    for code in ("DAL", "EWR", "RNO"):
        out[f"wh_{code}"] = (df["warehouse"] == f"W-{code}").astype(int)
    return out[FEATURES]
