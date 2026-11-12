"""EIA-930(Hourly Electric Grid Monitor)の電源別発電量を取得する。

Electricity Maps は無料で1年分の履歴が取れないため、系統(BA)ごとの電源別発電量に
排出係数を掛けて炭素強度を自前で計算する(build_env.py)。APIキーは無料登録で取得し、
環境変数 EIA_API_KEY に入れる: https://www.eia.gov/opendata/register.php
注意: 発電ベースの炭素強度なので、他系統からの輸入電力は反映されない(論文で限界として明記)。
"""
import os

import pandas as pd

from .common import RAW, get_json, load_config

URL = "https://api.eia.gov/v2/electricity/rto/fuel-type-data/data/"
PAGE = 5000  # JSONの1リクエスト上限


def parse(rows):
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["time"] = pd.to_datetime(df["period"], format="%Y-%m-%dT%H", utc=True)
    df["mwh"] = pd.to_numeric(df["value"], errors="coerce")
    return df.pivot_table(index="time", columns="fueltype", values="mwh", aggfunc="sum")


def fetch_range(ba, start, end, api_key):
    rows, offset = [], 0
    while True:
        js = get_json(URL, {
            "api_key": api_key, "frequency": "hourly", "data[0]": "value",
            "facets[respondent][]": ba, "start": start, "end": end,
            "sort[0][column]": "period", "sort[0][direction]": "asc",
            "offset": offset, "length": PAGE,
        })
        batch = js["response"]["data"]
        rows += batch
        offset += len(batch)
        if not batch or offset >= int(js["response"]["total"]):
            return rows


def fetch(ba, year, api_key):
    """1年分を一度に取るとAPIがタイムアウトするため、1か月ずつ取得する。
    取得済みの月は data/raw/eia_cache/ に保存し、再実行時はそこから読む(途中から再開できる)。"""
    cache = RAW / "eia_cache"
    cache.mkdir(parents=True, exist_ok=True)
    frames = []
    for m in range(1, 13):
        f = cache / f"{ba}_{year}-{m:02d}.csv"
        if f.exists():
            frames.append(pd.read_csv(f))
            continue
        end = pd.Timestamp(year, m, 1) + pd.offsets.MonthEnd(0)
        rows = fetch_range(ba, f"{year}-{m:02d}-01T00", f"{end:%Y-%m-%d}T23", api_key)
        df = pd.DataFrame(rows)
        df.to_csv(f, index=False)
        frames.append(df)
        print(f"  {ba} {year}-{m:02d}: {len(df)} 行")
    return parse(pd.concat(frames).to_dict("records"))


def main():
    cfg = load_config()
    key = os.environ.get("EIA_API_KEY")
    if not key:
        raise SystemExit("環境変数 EIA_API_KEY を設定してください")
    RAW.mkdir(parents=True, exist_ok=True)
    for dc, site in cfg["sites"].items():
        out = RAW / f"eia_{dc}_{cfg['year']}.csv"
        if out.exists():
            print(f"{dc}: 取得済み({out.name})")
            continue
        df = fetch(site["eia_ba"], cfg["year"], key)
        df.to_csv(out)
        print(f"{dc} ({site['eia_ba']}): {len(df)} 時間分, 電源 {list(df.columns)}")


if __name__ == "__main__":
    main()
