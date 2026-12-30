from fastapi.testclient import TestClient

from api import app

c = TestClient(app)
ORDER = {"order_id": "ORD-1", "cust_lat": 37.77, "cust_lon": -122.42, "sku": "SKU-014",
         "qty": 1, "weight_kg": 3.2, "priority": "standard", "hour": 12, "dow": 2}


def test_health():
    assert c.get("/healthz").json()["ok"] is True


def test_route_picks_lowest_expected_cost():
    r = c.post("/v1/route", json=ORDER)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["pick"] == body["candidates"][0]
    assert all(0 <= x["p_late"] <= 1 for x in body["candidates"])


def test_hazmat_never_flies():
    r = c.post("/v1/route", json={**ORDER, "sku": "SKU-003"})
    if r.status_code == 200:
        assert all(x["carrier"] == "ground" for x in r.json()["candidates"])
    else:
        assert r.status_code == 409  # no stock anywhere this time


def test_bad_priority_is_422():
    assert c.post("/v1/route", json={**ORDER, "priority": "urgent"}).status_code == 422


def test_home_is_html():
    r = c.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    assert "Order Routing" in r.text


def test_metrics():
    m = c.get("/v1/metrics").json()
    assert 0.5 <= m["holdout_auc"] <= 1.0
