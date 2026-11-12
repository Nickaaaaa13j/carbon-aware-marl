"""実トレースで学習の上積みが消える理由の分析(2026-10-17 追加)。
2023年11〜12月(年の最後の8週間)・同じ負荷率で、実トレース(Alibaba 2018)と合成ワークロードの
「炭素貪欲法と先読みありの最適解の差(=どんな方策でも縮められる余地)」とワークロードの性質を比べる。
python -m src.trace_gap --out results/analysis_2026-10-17"""
import argparse, json
from pathlib import Path
import numpy as np
from .evalkit import ROOT, make_eval_env, run_logged, carbon_greedy_policy
from .oracle_lp import solve
from .train import summarize

p = argparse.ArgumentParser(); p.add_argument("--out"); a = p.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
T, H = 8760, 1344
trace = str(ROOT / "data/processed/trace_alibaba2018_jobs.csv")
cases = {"trace_load0.6": dict(load=0.6, trace=trace, task_servers=3000.0),
         "synthetic_load0.6": dict(load=0.6, trace="", task_servers=400.0),
         "synthetic_load0.8": dict(load=0.8, trace="", task_servers=400.0)}
res = {}
for name, kw in cases.items():
    for seed in (0, 1, 2):
        env = make_eval_env(kw["load"], 0.5, seed, trace=kw["trace"], task_servers=kw["task_servers"], year=2023, offset=0)
        s, _, _ = run_logged(env, carbon_greedy_policy(), start=T - H, hours=H)
        g = summarize(s)
        co2, _, _ = solve(env, verbose=False, start=T - H, end=T)
        w = env.workload[(env.workload.arrival_hour >= T - H)]
        b = w[w.cls == 0]
        work = (w.servers * w.duration_h)
        slack = b.deadline_h - b.arrival_hour - b.duration_h
        res[f"{name}_seed{seed}"] = {
            "greedy_kg_per_task": g["co2_kg_per_task"], "greedy_t": g["co2_t"], "greedy_dvr": g["dvr"],
            "oracle_t": round(co2 / 1e6, 3), "oracle_kg_per_task": round(co2 / 1e3 / len(w), 3),
            "headroom": round(1 - co2 / 1e6 / g["co2_t"], 4), "oracle_unmet_work_share": round(solve.unmet_share, 6),
            "batch_work_share": round(float((b.servers * b.duration_h).sum() / work.sum()), 3),
            "batch_median_duration_h": round(float(b.duration_h.median()), 3),
            "batch_slack_over_duration_median": round(float((slack / b.duration_h).median()), 2),
            "batch_work_weighted_slack_h": round(float((slack * b.servers * b.duration_h).sum() / (b.servers * b.duration_h).sum()), 2),
            "n_tasks": len(w)}
        print(name, seed, res[f"{name}_seed{seed}"], flush=True)
(out / "trace_gap.json").write_text(json.dumps(res, indent=1))
