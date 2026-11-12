"""輸入電力を含めた「消費ベース」の炭素強度を作る(EIA-930 の連系線データ)。

これまでの炭素強度は、その系統(BA)内の発電だけから計算していた(発電ベース)。実際には隣の系統から
電力を輸入しているので、DCが使う電気の炭素強度は輸入元の電源構成にも左右される。ここでは1段階の近似:

  CI_消費 = (自系統の発電量 × CI_発電 + Σ_j 系統jからの輸入量 × CI_j) / (自系統の発電量 + Σ_j 輸入量)

  - CI_j は隣接系統 j の発電ベースの炭素強度(j がさらに輸入している分は無視する = 1段階の近似)
  - 自系統から他系統への輸出は、自系統の電源構成の電気を送り出すとみなし、CIには影響させない

注意(要確認):
  - interchange-data の値の符号。EIA の説明では「正 = fromba から toba への流出(輸出)」。
    このスクリプトは実行時に、全連系線の合計が total interchange(region-data の TI)と同じ符号かを表示するので確認すること
  - 隣接系統の数が多い BA(BPAT など)は取得に時間がかかる。取得済みの月は data/raw/eia_cache/ から読む

実行(Colab): EIA_API_KEY を設定して python -m src.data.fetch_interchange
出力: data/processed/env_DC*_{year}.csv に列 carbon_intensity_consumption, import_share を追加する
"""
import os

import numpy as np
import pandas as pd

from .build_env import carbon_intensity
from .common import PROCESSED, RAW, get_json, hourly_index, load_config
from .fetch_eia import PAGE, fetch as fetch_fuel

URL = "https://api.eia.gov/v2/electricity/rto/interchange-data/data/"


def fetch_interchange(ba, year, api_key):
    """BA の全連系線の1時間ごとの交換電力 [MWh]。列 = 相手先 BA。正 = 輸出(要確認)。"""
    cache = RAW / "eia_cache"
    cache.mkdir(parents=True, exist_ok=True)
    frames = []
    for m in range(1, 13):
        f = cache / f"ix_{ba}_{year}-{m:02d}.csv"
        if f.exists():
            frames.append(pd.read_csv(f))
            continue
        end = pd.Timestamp(year, m, 1) + pd.offsets.MonthEnd(0)
        rows, offset = [], 0
        while True:
            js = get_json(URL, {
                "api_key": api_key, "frequency": "hourly", "data[0]": "value",
                "facets[fromba][]": ba, "start": f"{year}-{m:02d}-01T00", "end": f"{end:%Y-%m-%d}T23",
                "sort[0][column]": "period", "sort[0][direction]": "asc", "offset": offset, "length": PAGE,
            })
            batch = js["response"]["data"]
            rows += batch
            offset += len(batch)
            if not batch or offset >= int(js["response"]["total"]):
                break
        df = pd.DataFrame(rows)
        df.to_csv(f, index=False)
        frames.append(df)
        print(f"  連系線 {ba} {year}-{m:02d}: {len(df)} 行")
    df = pd.concat(frames)
    df["time"] = pd.to_datetime(df["period"], format="%Y-%m-%dT%H", utc=True)
    df["mwh"] = pd.to_numeric(df["value"], errors="coerce")
    return df.pivot_table(index="time", columns="toba", values="mwh", aggfunc="sum")


def consumption_ci(gen_mwh, ci_own, interchange, ci_neighbors):
    """gen_mwh: 自系統の発電量合計 (T,), ci_own: 発電ベースCI (T,),
    interchange: DataFrame(T × 相手先, 正=輸出), ci_neighbors: dict 相手先 → 発電ベースCI (T,)。
    戻り値: (消費ベースCI, 輸入の割合)"""
    imports = (-interchange).clip(lower=0).fillna(0)
    num = gen_mwh * ci_own
    den = gen_mwh.copy()
    for j in imports.columns:
        if j not in ci_neighbors:
            continue  # 炭素強度が取れない相手(カナダ・メキシコなど)は除く
        num = num + imports[j] * ci_neighbors[j]
        den = den + imports[j]
    ci = num / den.replace(0, np.nan)
    share = 1 - gen_mwh / den.replace(0, np.nan)
    return ci, share


def main():
    cfg = load_config()
    key = os.environ.get("EIA_API_KEY")
    if not key:
        raise SystemExit("環境変数 EIA_API_KEY を設定してください")
    year, idx, ef = cfg["year"], hourly_index(cfg["year"]), cfg["emission_factors"]
    ci_cache = {}

    def ci_of(ba):
        if ba not in ci_cache:
            try:
                gen = fetch_fuel(ba, year, key)
                ci_cache[ba] = (carbon_intensity(gen, ef, idx)[0],
                                gen[[c for c in gen.columns if c in ef]].clip(lower=0).fillna(0).sum(axis=1).reindex(idx))
            except Exception as e:  # 電源別データがない相手(海外など)
                print(f"  {ba}: 電源別データなし({type(e).__name__})。除外")
                ci_cache[ba] = None
        return ci_cache[ba]

    for dc, site in cfg["sites"].items():
        ba = site["eia_ba"]
        ix = fetch_interchange(ba, year, key).reindex(idx)
        own = ci_of(ba)
        neigh = {}
        for j in ix.columns:
            r = ci_of(j)
            if r is not None and r[0].notna().mean() > 0.5:
                neigh[j] = r[0]
        ci, share = consumption_ci(own[1].fillna(0), own[0], ix, neigh)
        print(f"{dc} ({ba}): 隣接 {list(ix.columns)}, 使用 {list(neigh)}; 純輸出の年平均 {ix.sum(axis=1).mean():.0f} MWh/h"
              f"(正なら輸出超過。region-data の TI と符号を照合すること)")
        print(f"  発電ベースCI 平均 {own[0].mean():.0f} → 消費ベース {ci.mean():.0f} gCO2/kWh, 輸入の割合 平均 {share.mean():.1%}")
        p = PROCESSED / f"env_{dc}_{year}.csv"
        env = pd.read_csv(p)
        env["carbon_intensity_consumption"] = ci.interpolate(limit=6).ffill().bfill().to_numpy()[:len(env)]
        env["import_share"] = share.fillna(0).to_numpy()[:len(env)]
        env.to_csv(p, index=False)
        print(f"  {p.name} に列を追加しました")


if __name__ == "__main__":
    main()
