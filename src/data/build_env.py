"""取得済みの生データから、シミュレータ入力 env_DC*_{year}.csv を作る。

出力列: time, hour, solar_mw, wind_mw, hydro_mw, res_total_mw, carbon_intensity
(プロトタイプの env_DC*_720h.csv と同じ列に time を足したもの)
最後に、プロトタイプで見つかった問題(風速単位・炭素強度の重なり)を自動チェックする。
"""
import numpy as np
import pandas as pd

from .common import PROCESSED, RAW, hourly_index, load_config

CFS_TO_M3S = 0.0283168


def solar_mw(ghi, pv):
    return pv["area_m2"] * pv["efficiency"] * ghi.clip(lower=0) * pv["performance_ratio"] / 1e6


def wind_mw(speed_ms, wcfg):
    from windpowerlib import WindTurbine
    pc = WindTurbine(turbine_type=wcfg["turbine_type"], hub_height=100).power_curve
    p = np.interp(speed_ms, pc["wind_speed"], pc["value"], left=0, right=0)
    p[speed_ms > wcfg["cut_out_ms"]] = 0
    return pd.Series(p, index=speed_ms.index) * wcfg["n_turbines"] / 1e6


def hydro_mw(q_cfs_daily, head_m, hcfg, idx):
    """日平均流量を時刻列に線形補間し、P = ρgQHη × dc_share [MW] にする。"""
    q = q_cfs_daily.copy()
    q.index = pd.to_datetime(q.index).tz_localize("UTC") + pd.Timedelta(hours=12)  # 日平均を正午に置く
    q = q.reindex(q.index.union(idx)).interpolate("time").ffill().bfill().reindex(idx)
    p_w = hcfg["rho"] * hcfg["g"] * q * CFS_TO_M3S * head_m * hcfg["efficiency"]
    return p_w * hcfg["dc_share"] / 1e6


def carbon_intensity(gen, factors, idx, max_gap_h=6):
    """電源別発電量 [MWh] から発電加重平均の排出係数 [gCO2/kWh] を求める。"""
    cols = [c for c in gen.columns if c in factors]
    g = gen[cols].clip(lower=0).fillna(0)
    total = g.sum(axis=1)
    ci = (g * pd.Series(factors)[cols]).sum(axis=1) / total.replace(0, np.nan)
    ci = ci.reindex(idx)
    missing = ci.isna().mean()
    return ci.interpolate(limit=max_gap_h).ffill().bfill(), missing


def build(cfg):
    year, idx = cfg["year"], hourly_index(cfg["year"])
    out = {}
    for dc, site in cfg["sites"].items():
        w = pd.read_csv(RAW / f"weather_{dc}_{year}.csv", index_col=0, parse_dates=True).reindex(idx)
        q = pd.read_csv(RAW / f"usgs_{dc}_{year}.csv", index_col=0, parse_dates=True)["q_cfs"]
        gen = pd.read_csv(RAW / f"eia_{dc}_{year}.csv", index_col=0, parse_dates=True)
        ci, ci_missing = carbon_intensity(gen, cfg["emission_factors"], idx)
        df = pd.DataFrame({
            "solar_mw": solar_mw(w["ghi_wm2"].fillna(0), cfg["pv"]),
            "wind_mw": wind_mw(w["wind_speed_100m_ms"].interpolate().fillna(0), cfg["wind"]),
            "hydro_mw": hydro_mw(q, site["head_m"], cfg["hydro"], idx),
        }, index=idx)
        df["res_total_mw"] = df.sum(axis=1)
        df["carbon_intensity"] = ci
        df.insert(0, "hour", np.arange(len(df)))
        df.attrs["ci_missing"] = ci_missing
        df.attrs["wind_speed_mean"] = w["wind_speed_100m_ms"].mean()
        out[dc] = df
    return out


def check(envs):
    """問題があれば警告を出す。戻り値は警告のリスト。"""
    warns = []
    for dc, df in envs.items():
        if df.attrs["wind_speed_mean"] > 15:
            warns.append(f"{dc}: 100m風速の平均 {df.attrs['wind_speed_mean']:.1f} は m/s として大きすぎる(単位を確認)")
        if (df["wind_mw"] == 0).mean() > 0.5:
            warns.append(f"{dc}: 風力ゼロの時間が {(df['wind_mw'] == 0).mean():.0%}")
        if df.attrs["ci_missing"] > 0.05:
            warns.append(f"{dc}: 炭素強度の欠測が {df.attrs['ci_missing']:.1%}(補間済み)")
    ci = pd.DataFrame({dc: df["carbon_intensity"] for dc, df in envs.items()})
    best = ci.idxmin(axis=1).value_counts(normalize=True)
    print("最も低炭素な拠点になる時間の割合:", best.round(3).to_dict())
    if best.max() > 0.95:
        warns.append(f"{best.idxmax()} が {best.max():.0%} の時間で最も低炭素。拠点選択がほぼ自明になる")
    return warns


def main():
    cfg = load_config()
    envs = build(cfg)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    for dc, df in envs.items():
        df.to_csv(PROCESSED / f"env_{dc}_{cfg['year']}.csv", index_label="time")
        print(f"{dc}: {len(df)} 時間, 炭素強度 {df.carbon_intensity.min():.0f}〜{df.carbon_intensity.max():.0f} gCO2/kWh, "
              f"再エネ平均 {df.res_total_mw.mean():.2f} MW")
    for w in check(envs):
        print("警告:", w)


if __name__ == "__main__":
    main()
