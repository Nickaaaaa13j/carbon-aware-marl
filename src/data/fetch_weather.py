"""Open-Meteo Historical Weather API から風速(100m)・GHI・気温を取得する。

プロトタイプでは風速が既定単位 km/h のまま m/s として扱われていたため、
wind_speed_unit=ms を必ず指定する。GHIは shortwave_radiation(直前1時間平均, W/m²)。
"""
import pandas as pd

from .common import RAW, get_json, load_config

URL = "https://archive-api.open-meteo.com/v1/archive"


def parse(js):
    h = js["hourly"]
    assert js["hourly_units"]["wind_speed_100m"] == "m/s", js["hourly_units"]
    df = pd.DataFrame({
        "time": pd.to_datetime(h["time"], utc=True),
        "wind_speed_100m_ms": h["wind_speed_100m"],
        "ghi_wm2": h["shortwave_radiation"],
        "temp_c": h["temperature_2m"],
    })
    return df.set_index("time")


def fetch(site, year):
    js = get_json(URL, {
        "latitude": site["lat"], "longitude": site["lon"],
        "start_date": f"{year}-01-01", "end_date": f"{year}-12-31",
        "hourly": "wind_speed_100m,shortwave_radiation,temperature_2m",
        "wind_speed_unit": "ms", "timezone": "GMT",
    })
    return parse(js)


def main():
    cfg = load_config()
    RAW.mkdir(parents=True, exist_ok=True)
    for dc, site in cfg["sites"].items():
        if (RAW / f"weather_{dc}_{cfg['year']}.csv").exists():
            print(f"{dc}: 取得済み")
            continue
        df = fetch(site, cfg["year"])
        df.to_csv(RAW / f"weather_{dc}_{cfg['year']}.csv")
        print(f"{dc}: {len(df)} rows, 風速平均 {df.wind_speed_100m_ms.mean():.1f} m/s")


if __name__ == "__main__":
    main()
