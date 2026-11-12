"""APIに接続せず、各APIのレスポンス形式を模したデータでパイプライン全体を通すテスト。
実行: python -m pytest tests -q (または python tests/test_pipeline.py)"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import build_env, common, fetch_eia, fetch_usgs, fetch_weather  # noqa: E402

YEAR = 2023
IDX = common.hourly_index(YEAR)
rng = np.random.default_rng(0)


def fake_weather(url, params, timeout=60):
    n = len(IDX)
    return {"hourly_units": {"wind_speed_100m": "m/s"},
            "hourly": {"time": IDX.strftime("%Y-%m-%dT%H:%M").tolist(),
                       "wind_speed_100m": rng.weibull(2, n) * 8,
                       "shortwave_radiation": np.clip(800 * np.sin((IDX.hour - 6) / 12 * np.pi), 0, None),
                       "temperature_2m": np.full(n, 15.0)}}


def fake_usgs(url, params, timeout=60):
    days = pd.date_range(f"{YEAR}-01-01", f"{YEAR}-12-31")
    q = 1000 + 800 * np.sin((days.dayofyear - 60) / 365 * 2 * np.pi)
    return {"value": {"timeSeries": [{"values": [{"value": [
        {"value": str(v), "qualifiers": ["A"], "dateTime": d.strftime("%Y-%m-%dT00:00:00.000")}
        for d, v in zip(days, q)]}]}]}}


def fake_eia(url, params, timeout=60):
    rows = []
    lo = pd.Timestamp(params["start"].replace("T", " ") + ":00", tz="UTC")
    hi = pd.Timestamp(params["end"].replace("T", " ") + ":00", tz="UTC")
    for t in IDX[(IDX >= lo) & (IDX <= hi)]:
        for fuel, base in {"NG": 500, "WND": 300, "SUN": 200 * max(0, np.sin((t.hour - 6) / 12 * np.pi)),
                           "WAT": 400, "BAT": -20}.items():
            rows.append({"period": t.strftime("%Y-%m-%dT%H"), "respondent": params["facets[respondent][]"],
                         "fueltype": fuel, "value": str(base * rng.uniform(0.5, 1.5))})
    off, ln = params["offset"], params["length"]
    return {"response": {"total": len(rows), "data": rows[off:off + ln]}}


def test_pipeline(tmp_path=None):
    tmp = Path(tmp_path or "/tmp/cam_test")
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)
    for m in (common, build_env, fetch_weather, fetch_usgs, fetch_eia):
        m.RAW, m.PROCESSED = tmp / "raw", tmp / "processed"
    fetch_weather.get_json, fetch_usgs.get_json, fetch_eia.get_json = fake_weather, fake_usgs, fake_eia
    import os
    os.environ["EIA_API_KEY"] = "dummy"
    for m in (fetch_weather, fetch_usgs, fetch_eia, build_env):
        m.main()
    for dc in ("DC1", "DC2", "DC3"):
        df = pd.read_csv(tmp / "processed" / f"env_{dc}_{YEAR}.csv")
        assert len(df) == 8760
        assert df.isna().sum().sum() == 0
        assert 11 <= df.carbon_intensity.min() and df.carbon_intensity.max() <= 820
        assert df.wind_mw.max() <= 3 * 2.01
        assert df.solar_mw.max() <= 50000 * 0.2 * 1000 * 0.8 / 1e6 + 1e-9
        assert df.hydro_mw.min() > 0


def test_wind_unit_check():
    df = pd.DataFrame({"wind_mw": [0, 0, 1], "carbon_intensity": [1, 2, 3]})
    df.attrs.update(wind_speed_mean=26.8, ci_missing=0)
    assert any("単位" in w for w in build_env.check({"DC3": df}))


if __name__ == "__main__":
    test_pipeline()
    test_wind_unit_check()
    print("OK")


def test_consumption_ci_mixes_imports():
    from src.data.fetch_interchange import consumption_ci
    idx = pd.date_range("2023-01-01", periods=3, freq="h", tz="UTC")
    gen = pd.Series([100.0, 100.0, 100.0], index=idx)
    own = pd.Series([100.0, 100.0, 100.0], index=idx)
    ix = pd.DataFrame({"A": [-100.0, 50.0, 0.0], "MEX": [-100.0, 0, 0]}, index=idx)  # 負=輸入
    ci, share = consumption_ci(gen, own, ix, {"A": pd.Series([500.0] * 3, index=idx)})
    assert np.allclose(ci.to_numpy(), [300.0, 100.0, 100.0])   # 1時間目は半分が500の輸入。MEXは除外
    assert np.allclose(share.to_numpy(), [0.5, 0.0, 0.0])


def test_trace_jobs_and_generator(tmp_path):
    from src.data.fetch_trace import jobs_from_tasks
    from src.env.workload import WorkloadConfig, generate
    df = pd.DataFrame({"task_name": ["M1", "R2_1", "M1"], "instance_num": [10, 2, 1], "job_name": ["j1", "j1", "j2"],
                       "task_type": [1, 1, 1], "status": ["Terminated"] * 3, "start_time": [100, 200, 50],
                       "end_time": [3700, 7300, 50], "plan_cpu": [100, 50, 100], "plan_mem": [1, 1, 1]})
    jobs = jobs_from_tasks(df)
    assert len(jobs) == 1 and abs(jobs.duration_h[0] - 2.0) < 1e-9 and jobs.cores[0] == 10
    p = tmp_path / "jobs.csv"
    pd.DataFrame({"duration_h": [0.5, 1.0, 3.0], "cores": [10, 20, 30]}).to_csv(p, index=False)
    w = generate(48, WorkloadConfig.realistic(load_factor=0.5, trace_csv=str(p)))
    assert set(w.duration_h.unique()) <= {0.5, 1.0, 3.0} and {"cls", "origin", "data_gb"} <= set(w.columns)
