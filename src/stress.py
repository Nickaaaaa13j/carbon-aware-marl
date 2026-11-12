"""学習済みモデルとベースラインを、ストレステストのシナリオで比較する。

例: python -m src.stress --model results/real_2023/mappo_relative_hourly_seed0.pt --seed 0
評価期間は年の最後の eval_hours 時間。シナリオはその開始から2週間後に duration 時間だけ起きる。
指標は「シナリオ期間を含む評価期間全体」の完了タスクあたりCO2と締切違反率。
"""
import argparse
import json

import numpy as np
import pandas as pd

from .baselines import carbon_greedy_policy, round_robin_policy, run_episode
from .env.datacenter_env import DCConfig, GeoDCEnv
from .env.hourly_env import HourlyGeoDCEnv
from .env.workload import WorkloadConfig, generate
from .marl.mappo import PPOConfig, Trainer
from .scenarios import add_spike, apply_outage, apply_res_drop

SCENARIOS = ["normal", "spike", "outage_dc1", "res_drop", "spike+outage_dc1"]


def build(a, scenario, t0):
    envs = [pd.read_csv(a.env_glob.format(i)) for i in (1, 2, 3)]
    T = len(envs[0])
    wcfg = WorkloadConfig(load_factor=a.load, seed=a.seed)
    wl = generate(T, wcfg)
    if "spike" in scenario:
        wl = add_spike(wl, t0, a.duration, a.spike_extra, wcfg)
    cfg = DCConfig(reward_mode="relative", violation_penalty=5, res_coverage=a.res_coverage, nominal_util=a.load,
                   marginal_alloc=a.marginal_alloc)
    env = GeoDCEnv(envs, wl, cfg, seed=a.seed)
    if "outage_dc1" in scenario:
        apply_outage(env, 0, t0, a.duration, 0.0)
    if "res_drop" in scenario:
        apply_res_drop(env, t0, a.duration, 0.2)
    return env, T


def summarize(s):
    done = max(1, s["n_tasks"] - s["violations"])
    return {"co2_kg_per_task": round(s["co2_g"] / 1e3 / done, 2), "co2_t": round(s["co2_g"] / 1e6, 1),
            "dvr": round(s["dvr"], 4), "assigned": s["assigned"].tolist()}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--env-glob", default="data/processed/env_DC{}_2023.csv")
    p.add_argument("--load", type=float, default=0.6)
    p.add_argument("--res-coverage", type=float, default=0.5)
    p.add_argument("--marginal-alloc", action="store_true")
    p.add_argument("--eval-hours", type=int, default=1344)
    p.add_argument("--duration", type=int, default=72)
    p.add_argument("--spike-extra", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)

    res = {}
    for sc in SCENARIOS:
        env, T = build(a, sc, 0)
        start = T - a.eval_hours
        env, T = build(a, sc, start + 24 * 14)
        out = {"round_robin": summarize(run_episode(env, round_robin_policy(), start, a.eval_hours)),
               "carbon_greedy": summarize(run_episode(env, carbon_greedy_policy(), start, a.eval_hours))}
        henv = HourlyGeoDCEnv(env)
        tr = Trainer(henv, PPOConfig())
        tr.load(a.model)
        pol = tr.policy(greedy=True)
        henv.reset(start_hour=start, hours=a.eval_hours)
        while not henv.done:
            henv.step(pol(henv))
        out["mappo"] = summarize(henv.finish())
        res[sc] = out
        g, m = out["carbon_greedy"], out["mappo"]
        print(f"{sc:18s} RR {out['round_robin']['co2_kg_per_task']:6.2f} (DVR {out['round_robin']['dvr']:.3f})  "
              f"貪欲 {g['co2_kg_per_task']:6.2f} (DVR {g['dvr']:.3f})  MAPPO {m['co2_kg_per_task']:6.2f} (DVR {m['dvr']:.3f})  "
              f"対貪欲 {m['co2_kg_per_task'] / g['co2_kg_per_task'] - 1:+.1%}")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
