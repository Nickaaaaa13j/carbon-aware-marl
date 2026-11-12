"""炭素を見ない基準(ラウンドロビン、発生地域で実行)を主結果の4条件×3シードで評価し、時間ごとのログも保存する。
python -m src.run_baselines_xyear --load 0.6 --res 0.5 --out results/analysis_2026-10-17"""
import argparse, json
from pathlib import Path
import numpy as np
from .evalkit import RUNS, RUNS_V2, make_eval_env, run_logged, local_policy, load_mappo, carbon_greedy_policy, round_robin_policy
from .train import summarize

p = argparse.ArgumentParser()
p.add_argument("--load"); p.add_argument("--res"); p.add_argument("--out"); p.add_argument("--sites", default="v1"); p.add_argument("--seeds", default="0,1,2")
a = p.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
for seed in map(int, a.seeds.split(",")):
    env = make_eval_env(float(a.load), float(a.res), seed, sites=a.sites)
    res, logs = {}, {}
    for name, pol in [("carbon_greedy", carbon_greedy_policy()), ("round_robin", round_robin_policy()), ("local", local_policy())]:
        s, al, u = run_logged(env, pol)
        res[name], logs[name + "_alloc"], logs[name + "_util"] = summarize(s), al, u
    s, al, u = run_logged(env, trainer=load_mappo((RUNS_V2 if a.sites == "v2" else RUNS)[(a.load, a.res)], seed, env))
    res["mappo"], logs["mappo_alloc"], logs["mappo_util"] = summarize(s), al, u
    tag = f"load{a.load}_res{a.res}_seed{seed}"
    (out / f"baselines_{tag}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    np.savez_compressed(out / f"logs_{tag}.npz", **logs)
    print(tag, {k: (v["co2_kg_per_task"], v["dvr"]) for k, v in res.items()}, flush=True)
