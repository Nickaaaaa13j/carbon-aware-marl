"""CO2と締切違反のトレードオフ(パレート)比較。

待つ貪欲法のパラメータ(余裕の閾値、炭素強度の閾値)を変えて (完了タスクあたりCO2, DVR) の曲線を作り、
学習済みMAPPOの点がその曲線より良いかを調べる。学習は不要。
例: python -m src.pareto --load 0.8 --out results/figures/pareto_load08.json
"""
import argparse
import json

import numpy as np
import pandas as pd

from .baselines import carbon_greedy_policy, run_episode
from .env.datacenter_env import DCConfig, GeoDCEnv
from .env.workload import WorkloadConfig, generate
from .train import summarize


def deferral_variant(slack_margin_h, ci_ratio):
    """炭素強度が直近24時間平均×ci_ratio以下のDCだけ入札。余裕がslack_margin_h未満なら全DCが入札"""
    def act(env):
        k, h = env.current_task(), min(env.t, env.T - 1)
        if k.deadline - env.t - k.duration < slack_margin_h:
            return np.ones(env.n_agents, int)
        return (env.ci_obs[:, h] <= env.ci_ma24[:, h] * ci_ratio).astype(int)
    return act


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--env-glob", default="data/processed/env_DC{}_2023.csv")
    p.add_argument("--load", type=float, default=0.8)
    p.add_argument("--res-coverage", type=float, default=0.5)
    p.add_argument("--eval-hours", type=int, default=1344)
    p.add_argument("--eval-start", type=int, default=-1, help="評価開始時刻。-1で年の最後")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    envs = [pd.read_csv(a.env_glob.format(i)) for i in (1, 2, 3)]
    T = len(envs[0])
    st = T - a.eval_hours if a.eval_start < 0 else a.eval_start
    grid = [(m, r) for m in (2, 3, 4, 6, 8, 12) for r in (1.0, 1.05, 1.1, 1.2)]
    out = []
    for seed in a.seeds:
        wl = generate(T, WorkloadConfig(load_factor=a.load, seed=seed))
        env = GeoDCEnv(envs, wl, DCConfig(episode_hours=168, reward_mode="relative", violation_penalty=5,
                                         res_coverage=a.res_coverage, nominal_util=a.load), seed=seed)
        g = summarize(run_episode(env, carbon_greedy_policy(), start_hour=st, hours=a.eval_hours))
        out.append({"seed": seed, "policy": "carbon_greedy", **g})
        for m, r in grid:
            s = summarize(run_episode(env, deferral_variant(m, r), start_hour=st, hours=a.eval_hours))
            out.append({"seed": seed, "policy": f"deferral_m{m}_r{r}", "slack_margin_h": m, "ci_ratio": r, **s})
            print(seed, m, r, s["co2_kg_per_task"], s["dvr"], flush=True)
    with open(a.out, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
