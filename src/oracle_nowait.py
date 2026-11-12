"""待たせない最適解と比べ、最適解との差のうち時間をずらす分を分ける(2026-10-20 追加)。python -m src.oracle_nowait trace 0"""
import json, sys
from .evalkit import make_eval_env, run_logged
from .baselines import carbon_greedy_policy
from .oracle_lp import solve
T, H = 8760, 1344
trace = "data/processed/trace_alibaba2018_jobs.csv"
case = sys.argv[1]; seed = int(sys.argv[2])
kw = dict(trace=trace, task_servers=3000.0) if case == "trace" else dict(trace="", task_servers=400.0)
env = make_eval_env(0.6, 0.5, seed, year=2023, offset=0, **kw)
s, _, _ = run_logged(env, carbon_greedy_policy(), start=T - H, hours=H)
n = s["n_tasks"] - s["violations"]
g = s["co2_g"] / 1e3 / n
full, _, _ = solve(env, verbose=False, start=T - H, end=T)
nw, _, _ = solve(env, verbose=False, start=T - H, end=T, no_wait=True)
nt = len(env.workload[(env.workload.arrival_hour >= T - H)])
r = {"case": case, "seed": seed, "greedy": g, "oracle": full / 1e3 / nt, "oracle_nowait": nw / 1e3 / nt}
print(json.dumps(r)); open(f"../out/nowait_{case}_{seed}.json", "w").write(json.dumps(r))
