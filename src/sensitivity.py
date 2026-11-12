"""仮に置いた数値の感度分析(2026-10-19 追加)。学習し直さず、主結果の学習済みモデル(負荷0.6・再エネ50%、5シード)を
転送の電力量と対話型タスクの割合を変えた2024年の評価環境で動かし、炭素貪欲法と比べる。
python -m src.sensitivity --out results/sensitivity_2026-10-19
"""
import argparse
from pathlib import Path

import pandas as pd

from .evalkit import RUNS, load_mappo, make_eval_env, run_logged
from .baselines import carbon_greedy_policy
from .train import summarize

CASES = [("transfer", 0.0), ("transfer", 0.05), ("transfer", 0.1), ("interactive", 0.3), ("interactive", 0.7)]
CASES_SLACK = [("slack", 3.0), ("slack", 12.0)]  # 締切までの余裕の中央値 [時間](基準は6)


def main():
    p = argparse.ArgumentParser(); p.add_argument("--out"); p.add_argument("--seeds", default="0,1,2,3,4"); p.add_argument("--only", default="")
    p.add_argument("--csv", default="sensitivity.csv"); a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = []
    cases = CASES_SLACK if a.only == "slack" else CASES
    for kind, v in cases:
        for seed in map(int, a.seeds.split(",")):
            kw = {kind: v}
            env = make_eval_env(0.6, 0.5, seed, **kw)
            g, _, _ = run_logged(env, carbon_greedy_policy())
            m, _, _ = run_logged(env, trainer=load_mappo(RUNS[("0.6", "0.5")], seed, env))
            for pol, s in (("carbon_greedy", summarize(g)), ("mappo", summarize(m))):
                rows.append({"kind": kind, "value": v, "seed": seed, "policy": pol, "co2_kg_per_task": s["co2_kg_per_task"],
                             "dvr": s["dvr"], "transfer_t": s.get("transfer_t")})
            print(kind, v, seed, rows[-2]["co2_kg_per_task"], rows[-1]["co2_kg_per_task"], flush=True)
            pd.DataFrame(rows).to_csv(out / a.csv, index=False)


if __name__ == "__main__":
    main()
