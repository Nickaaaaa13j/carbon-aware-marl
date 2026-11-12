"""先読みありの最適解(排出の下限の目安)を線形計画で求める(2026-10-17 追加)。

評価年(2024年)の実際の炭素強度と再エネ出力をすべて知っている前提で、バッチタスクの仕事を
「どのDCで・どの時間に何サーバー時間ずつ処理するか」を決める。対話型タスクは発生地域で即実行(固定)。
緩和(=MAPPOや貪欲法より有利な条件): 仕事は分割・中断・DC間で分けてよい(1時間あたりは台数まで)。
締切は守る(違反ゼロ、締切の時間の終わりまで処理してよい)。電力・排出・転送の計算は GeoDCEnv と同じ式。
1年を一度に解くと変数が約340万になるので、月ごとに到着したタスクを順に解き、
前の月のタスクが使った容量を次の月の空き容量から引く(月をまたぐ部分は少し不利になるだけで下限は保守的)。

python -m src.oracle_lp --load 0.6 --res 0.5 --seed 0
"""
import argparse
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

from .evalkit import make_eval_env

UNMET_COST = 1e7  # 処理しきれない仕事1サーバー時間あたりのコスト [g相当]。排出(1サーバー時間あたり最大でも数百g)より桁違いに大きい


def interactive_profile(env, w=None):
    """対話型タスクが発生地域で使うサーバー時間 (n_dc, T)。"""
    T = env.T
    w = env.workload if w is None else w
    prof = np.zeros((env.n_agents, T + 200))
    for r in w[w.cls == 1].itertuples():
        a, d = int(r.arrival_hour), float(r.duration_h)
        k = 0
        while d > 1e-9:
            prof[int(r.origin), a + k] += r.servers * min(1.0, d)
            d -= 1.0
            k += 1
    return prof[:, :T]


def solve(env, month_hours=24 * 31, verbose=True, start=0, end=None, no_wait=False):
    """start〜end の時間に到着したタスクだけを対象にし、排出も start〜end の時間だけ数える(GeoDCEnv の評価窓と同じ)。"""
    c, n = env.cfg, env.n_agents
    T = env.T if end is None else end
    w = env.workload[(env.workload.arrival_hour >= start) & (env.workload.arrival_hour < T)]
    ci, res = env.ci, env.res_mw  # 実際の値(観測誤差なし)
    prof = interactive_profile(env, w)[:, :T]
    fixed = np.minimum(prof, c.n_servers)        # 対話型は発生地域で実行(GeoDCEnv と同じ)
    over = prof - fixed                           # 発生地域が満杯の分は、同じ時間に他のDCで実行(どのDCかは線形計画が選ぶ)
    cap = c.n_servers - fixed
    b = w[w.cls == 0].copy()
    b["dl"] = np.minimum(np.ceil(b.deadline_h).astype(int), T)  # 締切の時間の終わりまで(緩和側)
    if no_wait:  # 待たせない(到着した時間から実行時間ぶんの時間だけ使える)。場所を選ぶ効果と仕事を分ける効果だけを測る
        b["dl"] = np.minimum(b.arrival_hour + np.ceil(b.duration_h).astype(int), b["dl"])
    # 年末を越える分は評価に入らない(GeoDCEnv も年末に走行中のタスクは完了扱い)ので、年内に処理できる分だけ求める
    b["work"] = np.minimum(b.servers * b.duration_h, b.servers * (b.dl - b.arrival_hour))
    # 同じ (到着, 締切, 発生地域) のタスクは緩和問題では区別できないのでまとめる
    g = b.groupby(["arrival_hour", "dl", "origin"]).agg(work=("work", "sum"), servers=("servers", "sum"),
                                                       data=("data_gb", "sum")).reset_index()
    g["only_other"] = False
    oo, ot = np.nonzero(over > 1e-6)
    if len(oo):
        import pandas as pd
        ov = pd.DataFrame({"arrival_hour": ot, "dl": ot + 1, "origin": oo, "work": over[oo, ot], "servers": over[oo, ot],
                           "data": 0.0, "only_other": True})
        g = pd.concat([g, ov], ignore_index=True)
    a_w = (c.p_max_w - c.p_idle_w) * np.array(c.pue) / 1e6        # MW / サーバー(使用率の分)
    idle_mw = c.n_servers * c.p_idle_w * np.array(c.pue) / 1e6   # MW(アイドル分、常にかかる)
    used_total = np.zeros((n, T))
    tr_g = 0.0
    unmet = 0.0
    starts = list(range(start, T, month_hours))
    for m0 in starts:
        gm = g[(g.arrival_hour >= m0) & (g.arrival_hour < m0 + month_hours)]
        if gm.empty:
            continue
        t_lo, t_hi = m0, min(T, int(gm.dl.max()))
        H = t_hi - t_lo
        # 変数: w[k, i, t] (サーバー時間) を列挙、続いて grid[i, t] (MWh)
        var_i, var_t, var_k = [], [], []
        for k, r in enumerate(gm.itertuples()):
            ts = np.arange(int(r.arrival_hour), int(r.dl))
            for i in range(n):
                if r.only_other and i == r.origin:
                    continue
                var_k.append(np.full(len(ts), k)); var_i.append(np.full(len(ts), i)); var_t.append(ts)
        vk, vi, vt = (np.concatenate(x) for x in (var_k, var_i, var_t))
        nw = len(vk)
        work = gm.work.to_numpy(); data = gm.data.to_numpy(); orig = gm.origin.to_numpy().astype(int)
        # 転送の排出(仕事1サーバー時間あたり): 別地域で処理する割合 × データ量 × kWh/GB × 平均CI
        tr = np.where(vi != orig[vk], data[vk] / np.maximum(work[vk], 1e-9) * c.transfer_kwh_per_gb * 0.5 * (ci[vi, vt] + ci[orig[vk], vt]), 0.0)
        ng = n * H
        ng_u = len(gm)  # 処理しきれない仕事(違反)。容量が足りない時間だけ使われるよう、非常に大きいコストを付ける
        cost = np.concatenate([tr, (ci[:, t_lo:t_hi] * 1000).ravel(), np.full(ng_u, UNMET_COST)])  # grid [MWh] × 1000 kWh × gCO2/kWh
        # 等式: 各グループの仕事を締切までに全部処理
        A_eq = sp.hstack([sp.csr_matrix((np.ones(nw), (vk, np.arange(nw))), shape=(len(gm), nw + ng)), sp.identity(ng_u)]).tocsr()
        b_eq = work
        # 不等式1: 容量  sum_k w[k,i,t] <= 台数 − 対話型 − 前の月までのタスクの使用
        cell = vi * H + (vt - t_lo)
        A_cap = sp.csr_matrix((np.ones(nw), (cell, np.arange(nw))), shape=(ng, nw + ng + ng_u))
        b_cap = (cap[:, t_lo:t_hi] - used_total[:, t_lo:t_hi]).ravel()
        # 不等式2: 1時間に処理できるのは台数まで  sum_i w[k,i,t] <= servers_k
        kt = vk * H + (vt - t_lo)
        uniq, kt_idx = np.unique(kt, return_inverse=True)
        A_srv = sp.csr_matrix((np.ones(nw), (kt_idx, np.arange(nw))), shape=(len(uniq), nw + ng + ng_u))
        b_srv = gm.servers.to_numpy()[uniq // H]
        # 不等式3: grid >= P - RES  →  a_w[i]*sum_k w - grid <= RES - idle - a_w*(対話型 + 前の月までの使用)
        A_g = sp.hstack([sp.csr_matrix((a_w[vi], (cell, np.arange(nw))), shape=(ng, nw)), -sp.identity(ng),
                         sp.csr_matrix((ng, ng_u))]).tocsr()
        b_g = (res[:, t_lo:t_hi] - idle_mw[:, None] - a_w[:, None] * (fixed[:, t_lo:t_hi] + used_total[:, t_lo:t_hi])).ravel()
        A_ub = sp.vstack([A_cap, A_srv, A_g]).tocsr()
        b_ub = np.concatenate([b_cap, b_srv, b_g])
        sol = linprog(cost, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=(0, None), method="highs")
        if sol.status != 0:
            raise RuntimeError(f"month {m0}: {sol.message}")
        x = sol.x[:nw]
        np.add.at(used_total, (vi, vt), x)
        unmet += float(sol.x[nw + ng:].sum())
        tr_g += float(tr @ x)
        if verbose:
            print(f"  hours {m0}-{t_hi}: groups {len(gm)}, vars {nw + ng}, obj {sol.fun / 1e6:.1f} t", flush=True)
    # 最後に1年全体の排出を、決まった使用量から GeoDCEnv と同じ式で数え直す(月をまたぐ重なりも正しく数える)
    p_mw = idle_mw[:, None] + a_w[:, None] * np.minimum(c.n_servers, used_total + fixed)
    grid = np.maximum(0.0, p_mw - res[:, :T])[:, start:]
    co2_g = float((grid * 1000 * ci[:, start:T]).sum()) + tr_g
    solve.unmet_share = unmet / max(1e-9, float(g.work.sum()))  # 処理しきれなかった仕事の割合
    return co2_g, used_total, tr_g


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--load", type=float, default=0.6)
    p.add_argument("--res", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results/analysis_2026-10-17")
    p.add_argument("--sites", default="v1")
    a = p.parse_args()
    env = make_eval_env(a.load, a.res, a.seed, sites=a.sites)
    co2, used, tr = solve(env)
    n_tasks = len(env.workload)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    r = {"co2_t": round(co2 / 1e6, 3), "co2_kg_per_task": round(co2 / 1e3 / n_tasks, 3), "transfer_t": round(tr / 1e6, 3), "n_tasks": n_tasks, "unmet_work_share": round(solve.unmet_share, 6)}
    (out / f"oracle_load{a.load}_res{a.res}_seed{a.seed}.json").write_text(json.dumps(r, indent=1))
    np.save(out / f"oracle_used_load{a.load}_res{a.res}_seed{a.seed}.npy", used)
    print(r)


if __name__ == "__main__":
    main()
