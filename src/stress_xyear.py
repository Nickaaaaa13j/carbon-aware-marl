"""現実寄りの環境(2023年学習 → 2024年評価)で、学習済みモデルとベースラインをストレステストのシナリオで比較する(2026-10-17 追加)。

評価窓は2週間。シナリオは窓の開始から3日後に duration 時間だけ起きる。窓は季節ごとに4つ(2月・5月・8月・11月の初め)。
指標は窓全体の完了タスクあたりCO2と締切違反率(対話型・バッチ込み)。
窓の終わりにまだ待っていて締切が窓の外にあるタスクは、違反でも完了でもないので数から外す
(GeoDCEnv.finish は待ち行列に残ったタスクを違反とするので、短い窓では待つ方策の違反率が実際より高く出る)。
python -m src.stress_xyear --load 0.6 --seeds 0,1,2,3,4 --out results/stress_xyear_2026-10-17
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from .baselines import carbon_greedy_policy, round_robin_policy, run_episode
from .env.datacenter_env import GeoDCEnv
from .env.hourly_env import HourlyGeoDCEnv
from .env.workload import WorkloadConfig, generate
from .evalkit import RUNS, load_envs, load_mappo, local_policy, make_eval_env
from .scenarios import add_spike, apply_outage, apply_res_drop
from .train import summarize

SCENARIOS = ["normal", "spike", "outage_dc1", "res_drop", "spike+outage_dc1"]
WINDOWS = {"2月": 744, "5月": 2904, "8月": 5112, "11月": 7320}  # 2024年の各月1日0時(閏年)
WIN_H, LEAD_H = 24 * 14, 24 * 3


def build(load, res, seed, scenario, t0, duration, extra, cap_obs=False):
    env = make_eval_env(load, res, seed, cap_obs=cap_obs)
    if "spike" in scenario:
        base = env.workload
        wcfg = WorkloadConfig.realistic(load_factor=load, seed=seed + 1000, interactive_frac=0.5, trace_csv="",
                                        mean_servers_per_task=400.0)
        wl = add_spike(base, t0, duration, extra, wcfg, seed=seed + 5000)
        env = GeoDCEnv(load_envs(2024), wl, env.cfg, seed=seed + 1000)
    if "outage_dc1" in scenario:
        apply_outage(env, 0, t0, duration, 0.0)
    if "res_drop" in scenario:
        apply_res_drop(env, t0, duration, 0.2)
    orig = env.finish

    def finish():
        keep = [k for k in env.queue + env.pending if k.deadline <= env.t_end]
        env.stats["n_tasks"] -= len(env.queue) + len(env.pending) - len(keep)
        env.stats["n_interactive"] -= sum(k.cls == 1 for k in env.queue + env.pending if k.deadline > env.t_end)
        env.queue, env.pending = keep, []
        return orig()
    env.finish = finish
    return env


def run_all(env, model_dir, seed, start, hours, model_name=None):
    out = {}
    for name, pol in [("carbon_greedy", carbon_greedy_policy()), ("round_robin", round_robin_policy()), ("local", local_policy())]:
        out[name] = summarize(run_episode(env, pol, start_hour=start, hours=hours))
    tr = load_mappo(model_dir, seed, env, **({"name": model_name} if model_name else {}))
    he = HourlyGeoDCEnv(env)
    tr.env = he
    pol = tr.policy(greedy=True)
    he.reset(start_hour=start, hours=hours)
    while not he.done:
        he.step(pol(he))
    s = he.finish()
    s["low_carbon_share"] = float("nan")
    out["mappo"] = summarize(s)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--load", default="0.6")
    p.add_argument("--res", default="0.5")
    p.add_argument("--seeds", default="0,1,2,3,4")
    p.add_argument("--model-dir", default="", help="既定は主結果のモデル(evalkit.RUNS)")
    p.add_argument("--model-name", default="")
    p.add_argument("--tag", default="")
    p.add_argument("--cap-obs", action="store_true")
    p.add_argument("--duration", type=int, default=72)
    p.add_argument("--spike-extra", type=float, default=1.0)
    p.add_argument("--out", default="results/stress_xyear_2026-10-17")
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in map(int, a.seeds.split(",")):
        for wname, ws in WINDOWS.items():
            t0 = ws + LEAD_H
            for sc in SCENARIOS:
                env = build(float(a.load), float(a.res), seed, sc, t0, a.duration, a.spike_extra, a.cap_obs)
                r = run_all(env, a.model_dir or RUNS[(a.load, a.res)], seed, ws, WIN_H, a.model_name or None)
                for pol, v in r.items():
                    rows.append({"load": a.load, "seed": seed, "window": wname, "scenario": sc, "policy": pol,
                                 "co2_kg_per_task": v["co2_kg_per_task"], "dvr": v["dvr"], "n_tasks": v.get("n_tasks")})
                print(seed, wname, sc, {k: (v["co2_kg_per_task"], round(v["dvr"], 4)) for k, v in r.items()}, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / f"stress_load{a.load}{a.tag}.csv", index=False)
    print(df.pivot_table(index="scenario", columns="policy", values=["co2_kg_per_task", "dvr"], aggfunc="mean").round(4))


if __name__ == "__main__":
    main()
