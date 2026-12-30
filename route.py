"""Rule-augmented routing: hard business rules decide WHO MAY ship,
the ML score decides WHO SHOULD ship. Compares against the old nearest-warehouse policy."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from routing.features import featurize
from routing.sim import (CARRIERS, RNG, WAREHOUSES, haversine_km, make_orders,
                         shipping_cost, true_late_prob)

ART = Path(__file__).parent / "artifacts"
LATE_PENALTY = {  # $ cost of a missed promise; product owns these numbers
    "standard": float(os.environ.get("LATE_PENALTY_STANDARD", 25.0)),
    "express": float(os.environ.get("LATE_PENALTY_EXPRESS", 60.0)),
}
MIN_STOCK_TO_SHIP = 1

model = XGBClassifier()
model.load_model(ART / "late_model.json")


def live_state():
    """Pretend inventory + backlog feed. In production this comes from the OMS."""
    stock = {w.id: {f"SKU-{i:03d}": int(RNG.integers(0, 12)) for i in range(20)} for w in WAREHOUSES}
    backlog = {w.id: int(RNG.integers(0, 250)) for w in WAREHOUSES}
    return stock, backlog


def candidates(order, stock, backlog) -> pd.DataFrame:
    """RULES. Deterministic. A candidate that breaks a rule is never scored."""
    rows = []
    for w in WAREHOUSES:
        if stock[w.id][order.sku] < max(order.qty, MIN_STOCK_TO_SHIP):
            continue                                   # rule: must have stock
        for carrier in CARRIERS:
            if carrier == "express" and order.hazmat:
                continue                               # rule: hazmat never flies
            if order.priority == "express" and carrier == "ground" and order.weight_kg < 5:
                continue                               # rule: small express orders go express
            d = haversine_km(order.cust_lat, order.cust_lon, w.lat, w.lon)
            rows.append({**order._asdict(), "warehouse": w.id, "carrier": carrier,
                         "dist_km": round(d, 1), "backlog": backlog[w.id],
                         "cost": shipping_cost(w, carrier, order.weight_kg, d)})
    return pd.DataFrame(rows)


def choose_ml(order, stock, backlog):
    """SCORE. Expected total cost = shipping cost + P(late) * penalty."""
    c = candidates(order, stock, backlog)
    if c.empty:
        return None
    c["p_late"] = model.predict_proba(featurize(c))[:, 1]
    c["expected_cost"] = c["cost"] + c["p_late"] * LATE_PENALTY[order.priority]
    return c.sort_values("expected_cost").iloc[0]


def choose_nearest(order, stock, backlog):
    """Old policy: nearest warehouse with stock, cheapest allowed carrier."""
    c = candidates(order, stock, backlog)
    if c.empty:
        return None
    return c.sort_values(["dist_km", "cost"]).iloc[0]


def simulate(policy, orders, states, n_label):
    """Same orders, same stock, same backlog for every policy. Outcomes are the
    hidden truth's expected values, so the comparison has no dice noise."""
    total_cost, late, ship_cost, shipped, unroutable = 0.0, 0.0, 0.0, 0, 0
    for o, (stock, backlog) in zip(orders.itertuples(index=False), states):
        pick = policy(o, stock, backlog)
        if pick is None:
            unroutable += 1
            continue
        p = true_late_prob(pick.warehouse, pick.carrier, o.priority, o.weight_kg,
                           pick.dist_km, o.hour, o.dow, pick.backlog)
        ship_cost += pick.cost
        total_cost += pick.cost + p * LATE_PENALTY[o.priority]
        late += p
        shipped += 1
    return {"policy": n_label, "shipped": shipped, "unroutable": unroutable,
            "late_rate": round(late / shipped, 3),
            "avg_ship_cost": round(ship_cost / shipped, 2),
            "avg_cost_incl_penalty": round(total_cost / shipped, 2)}


if __name__ == "__main__":
    orders = make_orders(3000)

    # 1. Explain one decision, end to end.
    o = next(orders.itertuples(index=False))
    stock, backlog = live_state()
    c = candidates(o, stock, backlog)
    c["p_late"] = model.predict_proba(featurize(c))[:, 1].round(3)
    c["expected_cost"] = (c["cost"] + c["p_late"] * LATE_PENALTY[o.priority]).round(2)
    print(f"\nOrder {o.order_id}: {o.sku} x{o.qty}, {o.weight_kg} kg, {o.priority}, hazmat={o.hazmat}, dow={o.dow}, hour={o.hour}")
    print(c[["warehouse", "carrier", "dist_km", "backlog", "cost", "p_late", "expected_cost"]]
          .sort_values("expected_cost").to_string(index=False))

    # 2. Old policy vs rules+ML on the same orders.
    print()
    states = [live_state() for _ in range(len(orders))]
    res = pd.DataFrame([simulate(choose_nearest, orders, states, "nearest (old)"),
                        simulate(choose_ml, orders, states, "rules + ML")])
    print(res.to_string(index=False))
    (ART / "comparison.json").write_text(res.to_json(orient="records", indent=2))
