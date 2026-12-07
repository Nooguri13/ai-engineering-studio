"""Time-series: models, rolling-origin backtest, robust anomaly alerts, CUSUM level shifts, CSV upload."""
import numpy as np
from fastapi.testclient import TestClient

from app.main import app
from app.timeseries import forecast as ts

client = TestClient(app)


def test_forecast_every_model_with_intervals():
    for model in ts.MODELS:
        r = client.post("/api/forecast/run", json={"model": model, "horizon": 14}).json()
        assert len(r["forecast"]) == 14 and r["dates"][0] == "2027-01-01"
        assert all(lo <= f <= hi for lo, f, hi in zip(r["lower"], r["forecast"], r["upper"]))
    assert client.post("/api/forecast/run", json={"model": "prophet"}).status_code == 400


def test_holt_winters_learns_weekly_season():
    t = np.arange(140)
    y = 100 + np.array([0, 5, 5, 5, 5, -20, -30])[t % 7]
    _, pred, _ = ts.fit_predict(y.astype(float), "holt_winters", 7)
    assert np.allclose(pred, y[:7], atol=3)


def test_backtest_ranks_models():
    r = client.post("/api/forecast/backtest", json={"horizon": 28, "folds": 4}).json()
    assert {x["model"] for x in r["results"]} == set(ts.MODELS)
    assert r["best"] in ("seasonal_naive", "holt_winters")
    assert r["results"][0]["mae"] <= r["results"][-1]["mae"]


def test_anomaly_alerts_find_injected_events():
    r = client.post("/api/forecast/anomalies", json={}).json()
    starts = {a["start"] for a in r["alerts"]}
    assert {"2025-07-20", "2026-02-15", "2026-06-05"} <= starts
    assert r["score"]["recall"] == 1.0
    assert [s["date"] for s in r["level_shifts"]] == ["2026-10-13"]


def test_cusum_ignores_single_spikes():
    rng = np.random.default_rng(0)
    resid = rng.normal(0, 1, 300)
    resid[100] = 40
    assert ts.cusum(resid) == []
    resid[200:] += 3
    assert ts.cusum(resid)[0]["index"] in range(195, 206)


def test_csv_upload_and_custom_series():
    csv = "day,sales\n" + "\n".join(f"2025-01-{d:02d},{100 + d}" for d in range(1, 32)) + "\n2025-02-02,140\n"
    up = client.post("/api/forecast/upload", files={"file": ("s.csv", csv, "text/csv")}).json()
    assert len(up["dates"]) == 33 and up["values"][31] == 131  # 2025-02-01 forward-filled
    r = client.post("/api/forecast/run", json={"series": {"dates": up["dates"], "values": up["values"]}, "model": "naive", "horizon": 3}).json()
    assert r["forecast"] == [140.0] * 3
    assert client.post("/api/forecast/upload", files={"file": ("x.csv", "a,b\nx,y\n", "text/csv")}).status_code == 400
    bad = {"series": {"dates": up["dates"][:30], "values": up["values"]}}
    assert client.post("/api/forecast/run", json=bad).status_code == 422


def test_no_false_alerts_on_repeating_weeks_and_fractional_shift():
    import numpy as np
    from datetime import date, timedelta
    v = [100, 120, 130, 125, 118, 60, 55] * 20
    d = [(date(2025, 1, 1) + timedelta(days=i)).isoformat() for i in range(len(v))]
    assert ts.detect_anomalies(d, v)["alerts"] == []
    r = np.r_[np.full(100, 0.02), np.full(100, 0.04)]
    assert ts.cusum(r[7:] - r[:-7])


def test_short_history_gaps_and_stable_spikes():
    import numpy as np
    from datetime import date, timedelta
    y = np.r_[np.full(27, 50.0), [5.0, 5.0, 5.0]]
    assert min(ts.fit_predict(y, "fourier_regression", 30)[1]) >= 0
    d = [(date(2025, 1, 1) + timedelta(days=i)).isoformat() for i in range(120)]
    stable = 1000 + np.sin(np.arange(120)) * 1.0
    stable[90] += 20
    assert any(a["peak"] == d[90] for a in ts.detect_anomalies(d, stable.tolist())["alerts"])
    grow = (100 + np.arange(120) * 2.0).tolist()
    gap = [False] * 120
    for i in range(60, 70):
        grow[i], gap[i] = grow[59], True
    res = ts.detect_anomalies(d, grow, imputed=gap)
    assert not any(res["flags"][60:70]) and not [s for s in res["level_shifts"] if s["direction"] == "down"]


def test_weekday_only_upload_gradual_growth_has_no_shift():
    from datetime import date, timedelta
    d = [(date(2025, 1, 6) + timedelta(days=i)) for i in range(140)]
    vals = [100 + i * 0.5 + (i % 7) * 0.1 for i in range(140)]
    gap = [x.weekday() >= 5 for x in d]
    for i, g in enumerate(gap):
        if g:
            vals[i] = vals[i - 1]
    res = ts.detect_anomalies([x.isoformat() for x in d], vals, imputed=gap)
    assert res["level_shifts"] == []


def test_spikes_around_gap_do_not_combine_into_shift():
    import numpy as np
    from datetime import date, timedelta
    n = 140
    d = [(date(2025, 1, 6) + timedelta(days=i)).isoformat() for i in range(n)]
    rng = np.random.default_rng(1)
    vals = (100 + rng.normal(0, 1, n)).tolist()
    gap = [False] * n
    vals[69] += 6
    for i in range(70, 80):
        vals[i], gap[i] = vals[69], True
    vals[80] += 6
    assert ts.detect_anomalies(d, vals, imputed=gap)["level_shifts"] == []


def test_weekend_gaps_do_not_erase_weekday_shift_evidence():
    import numpy as np
    rng = np.random.default_rng(3)
    n = 280
    resid = rng.normal(0, 1, n)
    resid[140:] += 2.0
    valid = np.array([i % 7 < 5 for i in range(n)])
    resid[~valid] = 0.0
    shifts = ts.cusum(resid, valid=valid)
    assert any(s["direction"] == "up" and s["detected_at"] >= 140 for s in shifts)
