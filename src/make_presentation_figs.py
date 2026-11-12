"""発表用の図(10回版の主結果)。python -m src.make_presentation_figs --out <dir>"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "results/analysis_10seed_2026-10-20/seeds10_full.csv"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
COND = [(0.6, 0.25, "負荷0.6\n再エネ25%"), (0.6, 0.5, "負荷0.6\n再エネ50%"),
        (0.6, 1.0, "負荷0.6\n再エネ100%"), (0.8, 0.5, "負荷0.8\n再エネ50%")]

plt.rcParams.update({"font.family": "IPAGothic", "font.size": 13, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})


def sub(d, load, res):
    return d[(d.load == load) & (d.res == res)].sort_values("seed")


def rel(s, col):
    return 100 * (s[col] / s.carbon_greedy - 1)


def style(ax):
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.axhline(0, color=INK2, lw=1)


def fig_methods(d, out):
    """図1: 炭素貪欲法に対するCO2の差(10回の平均±標準偏差)"""
    methods = [("deferral_greedy", "待つ貪欲法", ORANGE), ("forecast_deferral", "予測つき待つ貪欲法", AQUA),
               ("mappo", "MAPPO(提案)", BLUE)]
    fig, ax = plt.subplots(figsize=(10, 5.2))
    x, w = np.arange(len(COND)), 0.26
    for k, (col, lab, c) in enumerate(methods):
        m = [rel(sub(d, l, r), col).mean() for l, r, _ in COND]
        s = [rel(sub(d, l, r), col).std(ddof=1) for l, r, _ in COND]
        xs = x + (k - 1) * w
        ax.bar(xs, m, w - 0.03, color=c, label=lab, yerr=s, capsize=3, error_kw={"ecolor": INK2, "lw": 1})
        for xi, mi, si in zip(xs, m, s):  # 値はエラーバーの外側に置く
            ax.text(xi, mi + (si + 0.2 if mi >= 0 else -si - 0.2), f"{mi:+.1f}", ha="center",
                    va="bottom" if mi >= 0 else "top", fontsize=11, color=INK)
    style(ax)
    ax.set_xticks(x, [c[2] for c in COND])
    ax.set_ylabel("炭素貪欲法に対するCO2の差 [%]")
    ax.set_title("2024年の1年間での比較(2023年で学習、10回の平均±標準偏差)", color=INK, fontsize=14, loc="left")
    ax.legend(frameon=False, loc="upper right", ncol=3)
    ax.set_ylim(-6.5, 9)
    fig.tight_layout()
    fig.savefig(out / "fig1_methods_vs_greedy.png", dpi=200)


def fig_seeds(d, out):
    """図2: 回ごとのMAPPOと炭素貪欲法の差(40回中35回で下回る)"""
    fig, ax = plt.subplots(figsize=(10, 5))
    rng = np.random.default_rng(0)
    for i, (l, r, lab) in enumerate(COND):
        v = rel(sub(d, l, r), "mappo").to_numpy()
        xs = i + rng.uniform(-0.12, 0.12, len(v))
        ax.scatter(xs, v, s=60, color=BLUE, edgecolor=SURF, lw=1.5, zorder=3)
        ax.plot([i - 0.25, i + 0.25], [v.mean()] * 2, color=INK, lw=2, zorder=4)
        ax.text(i + 0.28, v.mean(), f"平均\n{v.mean():+.1f}%\n{(v < 0).sum()}/10回", va="center", fontsize=10.5, color=INK)
    style(ax)
    ax.set_xticks(range(len(COND)), [c[2] for c in COND])
    ax.set_xlim(-0.5, len(COND) - 0.1)
    ax.set_ylabel("炭素貪欲法に対するCO2の差 [%]")
    ax.set_title("MAPPOの回ごとの結果(点=1回、線=平均)。0より下なら炭素貪欲法よりCO2が少ない",
                 color=INK, fontsize=13, loc="left")
    fig.tight_layout()
    fig.savefig(out / "fig2_mappo_per_seed.png", dpi=200)


def fig_dvr(d, out):
    """図3: 締切違反率"""
    fig, ax = plt.subplots(figsize=(10, 4.6))
    x, w = np.arange(len(COND)), 0.36
    for k, (col, lab, c) in enumerate([("dvr_carbon_greedy", "炭素貪欲法", ORANGE), ("dvr_mappo", "MAPPO(提案)", BLUE)]):
        m = [100 * sub(d, l, r)[col].mean() + 1e-9 for l, r, _ in COND]  # 0.615 を 0.62 と四捨五入するため
        xs = x + (k - 0.5) * w
        ax.bar(xs, m, w - 0.04, color=c, label=lab)
        for xi, mi in zip(xs, m):
            ax.text(xi, mi + 0.01, f"{mi:.2f}%", ha="center", va="bottom", fontsize=11, color=INK)
    style(ax)
    ax.set_xticks(x, [c[2] for c in COND])
    ax.set_ylabel("締切違反率 [%]")
    ax.set_title("締切違反率(10回の平均)。負荷0.8ではMAPPOがやや高い", color=INK, fontsize=14, loc="left")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "fig3_violation_rate.png", dpi=200)


def fig_oracle(d, out):
    """図4: 減らせる余地(最適解)のうちMAPPOが取れた分"""
    fig, ax = plt.subplots(figsize=(10, 4.6))
    y = np.arange(len(COND))[::-1]
    for yi, (l, r, lab) in zip(y, COND):
        s = sub(d, l, r)
        o, m = -rel(s, "oracle").mean(), -rel(s, "mappo").mean()
        share = 100 * (rel(s, "mappo") / rel(s, "oracle")).mean()  # 第5章の表5.4と同じく回ごとの割合の平均
        ax.barh(yi, o, 0.55, color=GRID)
        ax.barh(yi, m, 0.55, color=BLUE)
        ax.text(o + 0.3, yi, f"最適解 {o:.1f}%減 のうち MAPPO {m:.1f}%減({share:.0f}%)", va="center",
                fontsize=11, color=INK)
    ax.set_yticks(y, [c[2].replace("\n", " ") for c in COND])
    ax.set_xlim(0, 36)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("炭素貪欲法からのCO2削減 [%]")
    ax.set_title("将来を完全に知っている最適解(灰)と、MAPPOが取れた分(青)", color=INK, fontsize=14, loc="left")
    fig.tight_layout()
    fig.savefig(out / "fig4_share_of_oracle.png", dpi=200)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(CSV)
    for f in (fig_methods, fig_seeds, fig_dvr, fig_oracle):
        f(d, out)


if __name__ == "__main__":
    main()
