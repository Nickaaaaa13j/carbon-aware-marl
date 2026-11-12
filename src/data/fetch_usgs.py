"""USGS の日平均流量(00060, 統計 00003)を取得する。

旧API(waterservices.usgs.gov)を先に試し、失敗したら新API(api.waterdata.usgs.gov の
OGC API)を試す。新APIのレスポンス形式は未検証のため、取れたら列を目視確認すること。
"""
import pandas as pd

from .common import RAW, get_json, load_config

LEGACY = "https://waterservices.usgs.gov/nwis/dv/"
OGC = "https://api.waterdata.usgs.gov/ogcapi/v0/collections/daily/items"


def parse_legacy(js):
    ts = js["value"]["timeSeries"]
    if not ts:
        return pd.Series(dtype=float)
    vals = ts[0]["values"][0]["value"]
    s = pd.Series({pd.Timestamp(v["dateTime"][:10]): float(v["value"]) for v in vals})
    return s[s >= 0]  # -999999 などの欠測値を除く


def parse_ogc(js):
    rows = {pd.Timestamp(f["properties"]["time"][:10]): float(f["properties"]["value"])
            for f in js.get("features", []) if f["properties"].get("value") is not None}
    return pd.Series(rows, dtype=float)


def fetch_site(site_no, year):
    try:
        js = get_json(LEGACY, {"format": "json", "sites": site_no, "parameterCd": "00060",
                               "statCd": "00003", "startDT": f"{year}-01-01", "endDT": f"{year}-12-31"})
        s = parse_legacy(js)
        if len(s):
            return s
    except Exception as e:  # noqa: BLE001
        print(f"  旧APIで失敗({site_no}): {e}")
    js = get_json(OGC, {"monitoring_location_id": f"USGS-{site_no}", "parameter_code": "00060",
                        "statistic_id": "00003", "time": f"{year}-01-01/{year}-12-31",
                        "limit": 1000, "f": "json"})
    return parse_ogc(js)


def main():
    cfg = load_config()
    year = cfg["year"]
    RAW.mkdir(parents=True, exist_ok=True)
    for dc, site in cfg["sites"].items():
        if (RAW / f"usgs_{dc}_{cfg['year']}.csv").exists():
            print(f"{dc}: 取得済み")
            continue
        s = fetch_site(site["usgs_site"], year)
        used = site["usgs_site"]
        if len(s) < 300 and site.get("usgs_site_fallback"):
            print(f"{dc}: {used} は {len(s)} 日分しかないため {site['usgs_site_fallback']} に切り替え")
            used = site["usgs_site_fallback"]
            s = fetch_site(used, year)
        s.sort_index().rename("q_cfs").rename_axis("date").to_csv(RAW / f"usgs_{dc}_{year}.csv")
        print(f"{dc}: 観測所 {used}, {len(s)} 日分")


if __name__ == "__main__":
    main()
