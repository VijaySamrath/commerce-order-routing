"""REST front for the router. Start: .venv/bin/uvicorn api:app --port 8000"""
from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from route import LATE_PENALTY, candidates, live_state, model
from routing.features import featurize
from routing.sim import HAZMAT, SKUS

ART = Path(__file__).parent / "artifacts"
STATIC = Path(__file__).parent / "static"
app = FastAPI(title="Order routing demo", version="0.1.0")


class Order(BaseModel):
    order_id: str = Field(examples=["ORD-000123"])
    cust_lat: float = Field(ge=-90, le=90, examples=[37.77])
    cust_lon: float = Field(ge=-180, le=180, examples=[-122.42])
    sku: str = Field(examples=["SKU-014"])
    qty: int = Field(ge=1, le=100, examples=[1])
    weight_kg: float = Field(gt=0, le=200, examples=[3.2])
    priority: str = Field(pattern="^(standard|express)$", examples=["standard"])
    hour: int = Field(ge=0, le=23, examples=[12])
    dow: int = Field(ge=0, le=6, description="0=Mon .. 6=Sun", examples=[2])

    @property
    def hazmat(self) -> bool:
        return self.sku in HAZMAT

    def _asdict(self) -> dict:  # candidates() expects a namedtuple-like row
        return {**self.model_dump(), "hazmat": self.hazmat}


class Candidate(BaseModel):
    warehouse: str
    carrier: str
    dist_km: float
    backlog: int
    ship_cost: float
    p_late: float
    expected_cost: float


class RouteDecision(BaseModel):
    order_id: str
    pick: Candidate
    candidates: list[Candidate]
    late_penalty: float
    rules_applied: list[str]


RULES = ["stock >= qty", "hazmat never flies", "small express orders go express"]


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home():
    return (STATIC / "index.html").read_text()


@app.get("/v1/metrics")
def metrics():
    """Holdout metrics recorded at training time (from artifacts/metrics.json)."""
    return json.loads((ART / "metrics.json").read_text())


@app.get("/healthz")
def healthz():
    return {"ok": True, "model": str(ART / "late_model.json"), "skus": len(SKUS)}


@app.post("/v1/route", response_model=RouteDecision)
def route(order: Order):
    if order.sku not in SKUS:
        raise HTTPException(422, f"unknown sku {order.sku}")
    stock, backlog = live_state()
    c = candidates(order, stock, backlog)
    if c.empty:
        raise HTTPException(409, "no warehouse can ship this order under current rules")
    c["p_late"] = model.predict_proba(featurize(c))[:, 1]
    penalty = LATE_PENALTY[order.priority]
    c["expected_cost"] = c["cost"] + c["p_late"] * penalty
    c = c.sort_values("expected_cost")
    cands = [Candidate(warehouse=r.warehouse, carrier=r.carrier, dist_km=round(r.dist_km, 1),
                       backlog=int(r.backlog), ship_cost=round(r.cost, 2),
                       p_late=round(float(r.p_late), 3), expected_cost=round(float(r.expected_cost), 2))
             for r in c.itertuples(index=False)]
    return RouteDecision(order_id=order.order_id, pick=cands[0], candidates=cands,
                         late_penalty=penalty, rules_applied=RULES)
