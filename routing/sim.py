"""Synthetic commerce world: 3 warehouses, 2 carriers, orders, and the hidden
truth that decides whether a shipment arrives late.

The routing engine never sees `true_late_prob`. It only sees the history
(what we shipped, and whether it was late), like a real OMS would.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

RNG = np.random.default_rng(7)


@dataclass(frozen=True)
class Warehouse:
    id: str
    name: str
    lat: float
    lon: float
    handling_cost: float   # $ per order
    cost_per_kg_km: float  # $ per kg per 1000 km


WAREHOUSES = [
    Warehouse("W-DAL", "Dallas", 32.8, -96.8, 2.0, 0.9),
    Warehouse("W-EWR", "Newark", 40.7, -74.2, 2.5, 1.0),
    Warehouse("W-RNO", "Reno", 39.5, -119.8, 1.5, 0.8),
]
CARRIERS = {"ground": {"base": 6.0, "per_kg": 0.6},
            "express": {"base": 18.0, "per_kg": 1.4}}
PROMISED_DAYS = {"standard": 5, "express": 2}
SKUS = [f"SKU-{i:03d}" for i in range(20)]
HAZMAT = {"SKU-003", "SKU-011"}  # cannot fly


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def shipping_cost(wh: Warehouse, carrier: str, weight_kg: float, dist_km: float) -> float:
    c = CARRIERS[carrier]
    return wh.handling_cost + c["base"] + c["per_kg"] * weight_kg + wh.cost_per_kg_km * weight_kg * dist_km / 1000


def true_late_prob(wh_id: str, carrier: str, priority: str, weight_kg: float,
                   dist_km: float, hour: int, dow: int, backlog: int) -> float:
    """Hidden ground truth. The model has to learn this from data."""
    if carrier == "express":
        days = 1.5 + dist_km / 4000
    else:
        days = 1.0 + dist_km / 800
    days += 0.4 * (backlog / 100)             # busy warehouse ships later
    if weight_kg > 20 and carrier == "ground":
        days += 0.8                           # heavy freight waits for a truck
    if dow >= 5:
        days += 0.7                           # weekend handling
    if wh_id == "W-RNO" and dow >= 4:
        days += 1.2                           # Reno is short-staffed Fri-Sun
    if hour >= 16:
        days += 0.5                           # after cutoff
    slack = PROMISED_DAYS[priority] - days
    return float(1 / (1 + math.exp(2.2 * slack)))  # sigmoid of how much we miss by


def make_orders(n: int) -> pd.DataFrame:
    lat = RNG.uniform(25.0, 48.0, n)
    lon = RNG.uniform(-123.0, -70.0, n)
    df = pd.DataFrame({
        "order_id": [f"ORD-{i:06d}" for i in range(n)],
        "cust_lat": lat.round(3),
        "cust_lon": lon.round(3),
        "sku": RNG.choice(SKUS, n),
        "qty": RNG.integers(1, 5, n),
        "weight_kg": np.clip(RNG.lognormal(1.3, 0.7, n), 0.3, 40).round(2),
        "priority": RNG.choice(["standard", "express"], n, p=[0.75, 0.25]),
        "hour": RNG.integers(0, 24, n),
        "dow": RNG.integers(0, 7, n),
    })
    df["hazmat"] = df["sku"].isin(HAZMAT)
    return df


def make_history(n: int) -> pd.DataFrame:
    """What the business did in the past: a naive policy, with observed outcomes."""
    orders = make_orders(n)
    rows = []
    for o in orders.itertuples(index=False):
        # Past policy: nearest warehouse, express carrier only for express orders.
        # ~20% of past orders were manual overrides (stock-outs, ops judgement),
        # so the history also shows what happens when we ship from elsewhere.
        dists = {w.id: haversine_km(o.cust_lat, o.cust_lon, w.lat, w.lon) for w in WAREHOUSES}
        if RNG.random() < 0.2:
            wh_id = str(RNG.choice([w.id for w in WAREHOUSES]))
            carrier = "ground" if o.hazmat else str(RNG.choice(["ground", "express"]))
        else:
            wh_id = min(dists, key=dists.get)
            carrier = "express" if (o.priority == "express" and not o.hazmat) else "ground"
        wh = next(w for w in WAREHOUSES if w.id == wh_id)
        backlog = int(RNG.integers(0, 250))
        p = true_late_prob(wh_id, carrier, o.priority, o.weight_kg, dists[wh_id], o.hour, o.dow, backlog)
        rows.append({
            **o._asdict(),
            "warehouse": wh_id, "carrier": carrier, "backlog": backlog,
            "dist_km": round(dists[wh_id], 1),
            "cost": round(shipping_cost(wh, carrier, o.weight_kg, dists[wh_id]), 2),
            "late": int(RNG.random() < p),
        })
    return pd.DataFrame(rows)
