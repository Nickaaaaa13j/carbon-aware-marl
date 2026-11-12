"""2026-10-17 の追加分析の集計表と図。
python -m src.figures_analysis --dir results/analysis_2026-10-17"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .evalkit import load_envs

plt.rcParams["font.family"] = ["WenQuanYi Zen Hei", "DejaVu Sans"]
COND = [("0.6", "0.25", "負荷0.6・再エネ25%"), ("0.6", "0.5", "負荷0.6・再エネ50%"),
        ("0.6", "1.0", "負荷0.6・再エネ100%"), ("0.8", "0.5", "負荷0.8・再エネ50%")]
METHODS = [("local", "発生地域で実行"), ("round_robin", "ラウンドロビン"), ("carbon_greedy", "炭素貪欲法"),
           ("mappo", "MAPPO"), ("oracle", "先読みあり最適解")]


def table(d):
    rows = []
    for load, res, label in COND:
        for seed in range(5):
            f = d / f"baselines_load{load}_res{res}_seed{seed}.json"
            if not f.exists():
                continue
            r = json.loads(f.read_text())
            o = d / f"oracle_load{load}_res{res}_seed{seed}.json"
            row = {"条件": label, "seed": seed, **{m: r[m]["co2_kg_per_task"] for m, _ in METHODS if m in r},
                   **{f"dvr_{m}": r[m]["dvr"] for m, _ in METHODS if m in r}}
            if o.exists():
                ro = json.loads(o.read_text())
                row["oracle"] = ro["co2_kg_per_task"]
                row["oracle_unmet"] = ro.get("unmet_work_share", 0.0)
            rows.append(row)
    t = pd.DataFrame(rows)
    g, m = t["carbon_greedy"], t["mappo"]
    t["MAPPO対貪欲法"] = m / g - 1
    t["貪欲法対発生地域"] = g / t["local"] - 1
    t["MAPPO対発生地域"] = m / t["local"] - 1
    if "oracle" in t:
        t["最適解対貪欲法"] = t["oracle"] / g - 1
        t["埋めた割合"] = (g - m) / (g - t["oracle"])
    return t


def fig_methods(t, path):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    colors = {"local": "#9aa0a6", "round_robin": "#c4c7c5", "carbon_greedy": "#e37400", "mappo": "#1a73e8", "oracle": "#188038"}
    for yi, (_, _, label) in enumerate(COND):
        s = t[t["条件"] == label]
        if s.empty:
            continue
        ax.plot([s["oracle"].mean() if "oracle" in s and s["oracle"].notna().any() else s["carbon_greedy"].mean(),
                 s["local"].mean()], [yi, yi], color="#dadce0", lw=1, zorder=0)
        for m, name in METHODS:
            if m not in s or s[m].isna().all():
                continue
            v = s[m]
            ax.errorbar(v.mean(), yi, xerr=[[v.mean() - v.min()], [v.max() - v.mean()]], fmt="o", color=colors[m],
                        ms=7, capsize=3, label=name if yi == 0 else None)
    ax.set_yticks(range(len(COND)), [c[2] for c in COND])
    ax.invert_yaxis()
    ax.set_xlabel("完了タスクあたりCO2 [kg](2024年通年、3シードの平均と範囲)")
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=160)


def fig_season(d, path):
    es = load_envs(2024)
    m = pd.to_datetime(es[0].time).dt.month.to_numpy()
    ci = pd.DataFrame(np.stack([e.carbon_intensity for e in es]).T, columns=["DC1", "DC2", "DC3"]).groupby(m).mean()
    hydro = pd.Series(es[0].hydro_mw.to_numpy()).groupby(m).mean()
    share = {}
    for pol in ("carbon_greedy", "mappo"):
        v = []
        for seed in range(5):
            L = np.load(d / f"logs_load0.6_res0.5_seed{seed}.npz")
            a = pd.DataFrame(L[f"{pol}_alloc"]).groupby(m).sum()
            v.append((a[0] / a.sum(axis=1)).to_numpy())
        share[pol] = np.mean(v, axis=0)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    for col, c in zip(ci.columns, ("#188038", "#e37400", "#d93025")):
        axs[0].plot(ci.index, ci[col], marker="o", ms=3, color=c, label=col)
    ax2 = axs[0].twinx()
    ax2.bar(hydro.index, hydro, color="#1a73e8", alpha=0.15, label="DC1の水力出力 [MW]")
    ax2.set_ylabel("DC1の水力出力(拡縮前) [MW]", color="#1a73e8")
    axs[0].set_zorder(ax2.get_zorder() + 1); axs[0].patch.set_visible(False)
    axs[0].set_title("月平均の炭素強度(2024年)", fontsize=10)
    axs[0].set_ylabel("gCO2/kWh"); axs[0].set_xlabel("月"); axs[0].legend(fontsize=8, frameon=False)
    axs[1].plot(range(1, 13), share["carbon_greedy"] * 100, marker="o", ms=3, color="#e37400", label="炭素貪欲法")
    axs[1].plot(range(1, 13), share["mappo"] * 100, marker="o", ms=3, color="#1a73e8", label="MAPPO")
    axs[1].set_ylim(0, 100)
    axs[1].set_title("バッチ仕事のうちDC1に割り当てた割合(負荷0.6・再エネ50%)", fontsize=10)
    axs[1].set_ylabel("%"); axs[1].set_xlabel("月"); axs[1].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)


def congestion(d):
    rows = []
    for load in ("0.6", "0.8"):
        for seed in range(5):
            L = np.load(d / f"logs_load{load}_res0.5_seed{seed}.npz")
            for pol in ("local", "round_robin", "carbon_greedy", "mappo"):
                u, a = L[f"{pol}_util"], L[f"{pol}_alloc"]
                tot = a.sum(axis=1)
                rows.append({"負荷": load, "seed": seed, "方策": pol, "DC1が満杯の時間の割合": float((u[:, 0] >= 0.98).mean()),
                             "DC3へのバッチ割合": float(a[:, 2].sum() / a.sum()),
                             "1時間の割当量の99%点/平均": float(np.percentile(tot, 99) / tot.mean())})
    return pd.DataFrame(rows).groupby(["負荷", "方策"]).mean(numeric_only=True).drop(columns="seed")


def main():
    p = argparse.ArgumentParser(); p.add_argument("--dir"); a = p.parse_args()
    d = Path(a.dir)
    t = table(d)
    t.to_csv(d / "summary_table.csv", index=False)
    fig_methods(t, d / "methods_vs_oracle.png")
    fig_season(d, d / "seasonal_allocation.png")
    c = congestion(d)
    c.to_csv(d / "congestion.csv")
    pd.set_option("display.width", 200)
    print(t.groupby("条件").mean(numeric_only=True).round(4).T)
    print(c.round(3))


if __name__ == "__main__":
    main()
