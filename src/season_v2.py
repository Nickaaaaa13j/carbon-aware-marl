"""新しい拠点の組(v2)で、季節によって最も低炭素な拠点が入れ替わるときに割当先がついていくかを見る(2026-10-17 追加)。
python -m src.season_v2 --dir results/analysis_v2_2026-10-17 --load 0.6"""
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
DC = ["DC1 Spokane", "DC2 Santa Clara", "DC3 Charlotte"]
POL = [("carbon_greedy", "炭素貪欲法", "#e37400"), ("mappo", "MAPPO", "#1a73e8"), ("oracle", "先読みあり最適解", "#188038")]


def main():
    p = argparse.ArgumentParser(); p.add_argument("--dir"); p.add_argument("--load", default="0.6"); a = p.parse_args()
    d = Path(a.dir)
    es = load_envs(2024, sites="v2")
    ci = np.stack([e.carbon_intensity.to_numpy() for e in es])
    m = pd.to_datetime(es[0].time).dt.month.to_numpy()
    best = ci.argmin(axis=0)
    rows, shares = [], {}
    for pol, _, _ in POL:
        v, follow = [], []
        for seed in (0, 1, 2):
            if pol == "oracle":
                f = d / f"oracle_used_load{a.load}_res0.5_seed{seed}.npy"
                if not f.exists():
                    continue
                al = np.load(f).T  # (T, 3) バッチのサーバー時間
            else:
                f = d / f"logs_load{a.load}_res0.5_seed{seed}.npz"
                if not f.exists():
                    continue
                al = np.load(f)[f"{pol}_alloc"]  # 割り当てた時間に仕事全体を記録(最適解は実行した時間ごと)
            g = pd.DataFrame(al).groupby(m).sum()
            v.append((g.T / g.sum(axis=1)).T.to_numpy())
            follow.append(float(al[np.arange(len(best)), best].sum() / al.sum()))
        if v:
            shares[pol] = np.mean(v, axis=0)
            rows.append({"方策": pol, "その時間で最も低炭素なDCへの割合": np.mean(follow), "シード数": len(v)})
    win = pd.DataFrame({DC[i]: pd.Series(best == i).groupby(m).mean().to_numpy() for i in range(3)}, index=range(1, 13))
    mci = pd.DataFrame(ci.T, columns=DC).groupby(m).mean()
    out = {"follow": rows, "monthly_win_share": win.round(3).to_dict(), "monthly_ci": mci.round(1).to_dict(),
           "monthly_alloc_share": {k: pd.DataFrame(v, index=range(1, 13), columns=DC).round(3).to_dict() for k, v in shares.items()}}
    (d / f"season_v2_load{a.load}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    fig, axs = plt.subplots(1, 1 + len(shares), figsize=(4.2 * (1 + len(shares)), 3.6), sharey=False)
    cols = ("#188038", "#e37400", "#d93025")
    for i, c in enumerate(cols):
        axs[0].plot(mci.index, mci.iloc[:, i], marker="o", ms=3, color=c, label=DC[i])
    axs[0].set_title("月平均の炭素強度(2024年)", fontsize=10); axs[0].set_ylabel("gCO2/kWh"); axs[0].set_xlabel("月")
    axs[0].legend(fontsize=7, frameon=False)
    for ax, (pol, name, _) in zip(axs[1:], [x for x in POL if x[0] in shares]):
        s = shares[pol] * 100
        ax.stackplot(range(1, 13), s.T, colors=cols, alpha=0.8, labels=DC)
        ax.set_ylim(0, 100); ax.set_title(f"{name}: バッチの月別割当先 [%]", fontsize=10); ax.set_xlabel("月")
    fig.tight_layout(); fig.savefig(d / f"season_v2_load{a.load}.png", dpi=160)
    pd.set_option("display.width", 200)
    print(pd.DataFrame(rows).round(3)); print(win.round(2))
    for k, v in shares.items():
        print(k); print(pd.DataFrame(v, index=range(1, 13), columns=DC).round(2))


if __name__ == "__main__":
    main()
