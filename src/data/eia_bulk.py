"""EIA-930 の半年ごとの一括CSV(APIキー不要)から、fetch_eia.py と同じ形式の電源別発電量を作る(2026-10-17 追加)。

一括ファイル: https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_BALANCE_{year}_{Jan_Jun|Jul_Dec}.csv
時刻は API の period と同じく「UTCの時間の終わり」(BPAT 2024年で既存データと相関1.000を確認)。
蓄電(電池・揚水)は発電源ではないので除く。2024年後半から列名が細かく分かれたので、名前で電源にまとめる。
使い方: SITES_CONFIG=config/sites_v2.yaml DATA_RAW=raw_v2 DATA_YEAR=2024 python -m src.data.eia_bulk
"""
import pandas as pd

from .common import RAW, load_config

URL = "https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_BALANCE_{y}_{h}.csv"
CODES = {"Coal": "COL", "Natural Gas": "NG", "Nuclear": "NUC", "Petroleum": "OIL", "Hydropower": "WAT",
         "Solar": "SUN", "Wind": "WND", "Geothermal": "GEO", "Other Fuel": "OTH", "Unknown Fuel": "UNK"}


def _code(col):
    if "(Adjusted)" not in col or " from " not in col:
        return None
    src = col.split(" from ")[1]
    if src.startswith(("Battery", "Other Energy", "Unknown Energy", "Pumped")):
        return None
    return next((v for k, v in CODES.items() if k in src), None)


def load_half(path_or_url, bas):
    cols = pd.read_csv(path_or_url, nrows=0).columns
    use = {c: _code(c) for c in cols if _code(c)}
    d = pd.read_csv(path_or_url, usecols=["Balancing Authority", "UTC Time at End of Hour", *use], thousands=",", low_memory=False)
    d = d[d["Balancing Authority"].isin(bas)]
    d["time"] = pd.to_datetime(d["UTC Time at End of Hour"], format="%m/%d/%Y %I:%M:%S %p").dt.tz_localize("UTC")
    g = d[list(use)].apply(pd.to_numeric, errors="coerce")
    g = g.T.groupby([use[c] for c in g.columns]).sum(min_count=1).T
    g["ba"], g["time"] = d["Balancing Authority"].to_numpy(), d["time"].to_numpy()
    return g


def main(src_dir=None):
    cfg = load_config()
    year = cfg["year"]
    bas = {dc: s["eia_ba"] for dc, s in cfg["sites"].items()}
    halves = [load_half(f"{src_dir}/EIA930_BALANCE_{year}_{h}.csv" if src_dir else URL.format(y=year, h=h), set(bas.values()))
              for h in ("Jan_Jun", "Jul_Dec")]
    df = pd.concat(halves)
    RAW.mkdir(parents=True, exist_ok=True)
    for dc, ba in bas.items():
        out = df[df.ba == ba].drop(columns="ba").set_index("time").sort_index()
        out.to_csv(RAW / f"eia_{dc}_{year}.csv")
        print(f"{dc} ({ba}): {len(out)} 時間分, 電源 {list(out.columns)}")


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else None)
