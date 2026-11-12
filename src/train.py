"""学習とベースライン比較。

例(Colab):
  python -m src.train --algo mappo --env-glob "data/processed/env_DC{}_2023.csv" --episodes 300
  python -m src.train --algo ppo   --env-glob "data/processed/env_DC{}_2023.csv" --episodes 300
評価は学習に使っていない期間(既定: 年の最後の8週間)で、ベースラインと同じタスク列を使って行う。
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .baselines import (carbon_greedy_policy, deferral_greedy_policy, forecast_deferral_policy, random_policy,
                        round_robin_policy, run_episode)
from .env.datacenter_env import DCConfig, GeoDCEnv
from .env.hourly_env import HourlyGeoDCEnv
from .env.workload import WorkloadConfig, generate
from .marl.mappo import PPOConfig, Trainer


def summarize(s):
    done = max(1, s["n_tasks"] - s["violations"])
    # 違反したタスクは電力を使わないので、総CO2だけで比べると違反の多い方策が有利に見える。
    # 「完了タスクあたりのCO2」も併記する
    return {"co2_t": round(s["co2_g"] / 1e6, 3), "co2_kg_per_task": round(s["co2_g"] / 1e3 / done, 2),
            "dvr": round(s["dvr"], 4),
            "low_carbon_share": round(s["low_carbon_share"], 3) if s["low_carbon_share"] == s["low_carbon_share"] else None, "util_std": round(s["util_std"], 3),
            "assigned": s["assigned"].tolist(), "n_tasks": s["n_tasks"],
            "dvr_batch": round(s.get("dvr_batch", s["dvr"]), 4), "dvr_interactive": round(s.get("dvr_interactive", 0.0), 4),
            "transfer_t": round(s.get("transfer_g", 0.0) / 1e6, 3), "moved": int(s.get("moved", 0))}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--algo", default="mappo", choices=["mappo", "ppo"])
    p.add_argument("--env-glob", default="data/processed/env_DC{}_2023.csv")
    p.add_argument("--load", type=float, default=0.6)
    p.add_argument("--episodes", type=int, default=300)
    p.add_argument("--episode-hours", type=int, default=168)
    p.add_argument("--eval-hours", type=int, default=24 * 7 * 8)
    p.add_argument("--eval-start", type=int, default=-1,
                   help="評価期間の開始時刻(年初からの時間)。-1で年の最後。学習は評価期間と重ならない時刻だけを使う")
    p.add_argument("--reward", default="bonus", choices=["bonus", "emission", "relative", "marginal"])
    p.add_argument("--extended-obs", action="store_true")
    p.add_argument("--violation-penalty", type=float, default=0.5)
    p.add_argument("--hourly", action="store_true", help="1時間ごとの受け入れ方針(3択)で学習する")
    p.add_argument("--res-coverage", type=float, default=0.0, help="再エネの年間平均をDC平均電力のこの割合に揃える。0で実データのまま")
    p.add_argument("--perfect-info", action="store_true", help="炭素強度の遅れ・誤差と予測の誤差をなくす(--realistic と併用)")
    p.add_argument("--forecast-h", type=int, default=6, help="炭素強度の予測を何時間先まで平均するか")
    p.add_argument("--modes", default="", help="1時間版の方針を余裕のしきい値の段階にする(例: inf,12,6,2)")
    p.add_argument("--cap-obs", action="store_true", help="観測に各DCの受け入れ可能台数の割合を足す(拠点停止が見える)")
    p.add_argument("--surplus-obs", action="store_true", help="観測に各DCの再エネの余り(今と今後6時間の予測)を足す(--hourly で使用)")
    p.add_argument("--marginal-alloc", action="store_true", help="再エネの余りを考慮して実際の排出増が最小のDCに割り当てる")
    p.add_argument("--stress-train", action="store_true",
                   help="学習中にランダムな需要スパイク・拠点停止・再エネ急減を混ぜる(評価期間には入れない)")
    p.add_argument("--shield", type=float, default=0.0, help="締切の安全装置(時間)。0で無効")
    p.add_argument("--realistic", action="store_true",
                   help="現実寄りの設定: 対話型/バッチ型タスク、裾の重い分布、発生地域と転送コスト、"
                        "炭素強度の1時間遅れ+誤差、6時間予測、締切の安全装置(docs/realistic-redesign.md)")
    p.add_argument("--test-env-glob", default="", help="別の年のデータで評価する(例: env_DC{}_2024.csv)。"
                   "指定したときは学習年の全期間で学習し、評価は評価年の --eval-start から --eval-hours 時間")
    p.add_argument("--transfer-kwh-per-gb", type=float, default=0.02)
    p.add_argument("--interactive-frac", type=float, default=0.5)
    p.add_argument("--trace", default="", help="実トレースのジョブ分布CSV(src/data/fetch_trace.py の出力)")
    p.add_argument("--task-servers", type=float, default=400.0, help="1タスクの平均サーバー台数(トレース使用時は大きめにして件数を抑える)")
    p.add_argument("--ci-col", default="carbon_intensity",
                   help="炭素強度の列。carbon_intensity_consumption で輸入込み(src/data/fetch_interchange.py)")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--entropy", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results")
    a = p.parse_args(argv)

    def load_envs(glob):
        es = [pd.read_csv(glob.format(i)) for i in (1, 2, 3)]
        for e in es:
            e["carbon_intensity"] = e[a.ci_col]
        return es
    envs = load_envs(a.env_glob)
    T = len(envs[0])
    wcfg = (WorkloadConfig.realistic(load_factor=a.load, seed=a.seed, interactive_frac=a.interactive_frac,
                                     trace_csv=a.trace, mean_servers_per_task=a.task_servers)
            if a.realistic else WorkloadConfig(load_factor=a.load, seed=a.seed))
    wl = generate(T, wcfg)
    if a.stress_train:
        from .scenarios import add_spike
        rng0 = np.random.default_rng(a.seed + 1000)
        for k in range(20):  # 学習期間に3日間の需要2倍スパイクを20回入れる
            hi = T - 72 if a.test_env_glob else T - a.eval_hours - 72  # 別の年で評価するときは学習年の全期間に入れる
            st = int(rng0.integers(0, hi))  # 注: --eval-start 指定時も年末以外に入る場合あり
            wl = add_spike(wl, st, 72, 1.0, wcfg, seed=500 + k)
    real = dict(obs_lag_h=1, obs_noise=0.05, forecast_obs=True, interactive_local=True, fluid_hour=True,
                transfer_kwh_per_gb=a.transfer_kwh_per_gb, sla_guard=True) if a.realistic else {}
    if a.realistic:
        real["forecast_h"] = a.forecast_h
        if a.perfect_info:
            real.update(obs_lag_h=0, obs_noise=0.0, forecast_err=(0.0, 0.0))
    dcfg = DCConfig(episode_hours=a.episode_hours, reward_mode=a.reward, violation_penalty=a.violation_penalty,
                    extended_obs=a.extended_obs, deadline_shield_h=a.shield, res_coverage=a.res_coverage,
                    nominal_util=a.load, marginal_alloc=a.marginal_alloc, surplus_obs=a.surplus_obs, cap_obs=a.cap_obs,
                    hourly_modes=tuple(float(x) for x in a.modes.split(",")) if a.modes else (), **real)
    env = GeoDCEnv(envs, wl, dcfg, seed=a.seed)
    if a.test_env_glob:  # 別の年で評価: 学習は学習年の全期間
        eval_start, eval_end = T + 1, T + 1
    else:
        eval_start = T - a.eval_hours if a.eval_start < 0 else a.eval_start
        eval_end = eval_start + a.eval_hours
    # 学習エピソードの開始候補: エピソードが評価期間と重ならない時刻だけ
    starts = np.array([h for h in range(0, T - a.episode_hours)
                       if h + a.episode_hours <= eval_start or h >= eval_end])
    train_end = eval_start  # 互換のため(評価開始時刻)
    learn_env = HourlyGeoDCEnv(env) if a.hourly else env
    trainer = Trainer(learn_env, PPOConfig(algo=a.algo, seed=a.seed, lr=a.lr, entropy_coef=a.entropy))
    tag = f"{a.algo}_{a.reward}{'_ext' if a.extended_obs else ''}{'_hourly' if a.hourly else ''}{'_real' if a.realistic else ''}" \
          f"{'_stress' if a.stress_train else ''}{f'_eval{a.eval_start}' if a.eval_start >= 0 else ''}" \
          f"{'_xyear' if a.test_env_glob else ''}{'_perfect' if a.perfect_info else ''}{f'_fc{a.forecast_h}' if a.forecast_h != 6 else ''}{'_modes' if a.modes else ''}{'_cap' if a.cap_obs else ''}{'_sur' if a.surplus_obs else ''}{'_malloc' if a.marginal_alloc else ''}_seed{a.seed}"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    base_cap, base_res = env.capacity.copy(), env.res_mw.copy()
    hist, t0 = [], time.time()
    for ep in range(1, a.episodes + 1):
        start = int(starts[learn_env.rng.integers(0, len(starts))])
        if a.stress_train:
            from .scenarios import apply_outage, apply_res_drop
            env.capacity[:], env.res_mw[:] = base_cap, base_res
            r = env.rng
            if r.random() < 0.3:
                apply_outage(env, int(r.integers(3)), start + int(r.integers(0, a.episode_hours - 24)), int(r.integers(24, 73)), 0.0)
            if r.random() < 0.3:
                apply_res_drop(env, start + int(r.integers(0, a.episode_hours - 24)), int(r.integers(24, 73)), 0.2)
        buf, s = trainer.collect(start_hour=start)
        trainer.update(buf)
        hist.append({"episode": ep, "reward": float(buf["rew"].sum()), "co2_t": s["co2_g"] / 1e6, "dvr": s["dvr"]})
        if ep % 10 == 0 or ep == 1:
            print(f"ep {ep:4d}  reward {hist[-1]['reward']:9.1f}  CO2 {hist[-1]['co2_t']:8.2f} t  "
                  f"DVR {s['dvr']:.3f}  ({time.time() - t0:.0f}s)")
    if a.stress_train:
        env.capacity[:], env.res_mw[:] = base_cap, base_res
    trainer.save(out / f"{tag}.pt")
    pd.DataFrame(hist).to_csv(out / f"{tag}_history.csv", index=False)

    # 評価: 学習に使っていない期間(または別の年)、全手法で同じタスク列
    if a.test_env_glob:
        tenvs = load_envs(a.test_env_glob)
        tw = WorkloadConfig(**{**wcfg.__dict__, "seed": a.seed + 1000})
        env = GeoDCEnv(tenvs, generate(len(tenvs[0]), tw), dcfg, seed=a.seed + 1000)
        learn_env = HourlyGeoDCEnv(env) if a.hourly else env
        trainer.env = learn_env
        train_end = 0 if a.eval_start < 0 else a.eval_start
        a.eval_hours = min(a.eval_hours, len(tenvs[0]) - train_end)
    policies = {"random": random_policy(np.random.default_rng(a.seed)), "round_robin": round_robin_policy(),
                "carbon_greedy": carbon_greedy_policy(), "deferral_greedy": deferral_greedy_policy(),
                }
    if env.ci_fc6 is not None:
        policies["forecast_deferral"] = forecast_deferral_policy()
    if not a.hourly:
        policies[a.algo] = trainer.policy(greedy=True)
    res = {k: summarize(run_episode(env, pol, start_hour=train_end, hours=a.eval_hours)) for k, pol in policies.items()}
    if a.hourly:
        pol = trainer.policy(greedy=True)
        learn_env.reset(start_hour=train_end, hours=a.eval_hours)
        while not learn_env.done:
            learn_env.step(pol(learn_env))
        s = learn_env.finish()
        s["low_carbon_share"] = float("nan")
        res[a.algo] = summarize(s)
    for k, v in res.items():
        print(f"{k:17s} CO2 {v['co2_t']:9.2f} t  タスクあたり {v['co2_kg_per_task']:7.2f} kg  DVR {v['dvr']:.3f}"
              f"(バッチ {v['dvr_batch']:.3f}, 対話型 {v['dvr_interactive']:.3f})  転送 {v['transfer_t']:.2f} t  割当 {v['assigned']}")
    m = res[a.algo]["co2_kg_per_task"]
    for base in [k for k in ("round_robin", "carbon_greedy", "deferral_greedy", "forecast_deferral") if k in res]:
        print(f"{a.algo}: {base}比(タスクあたり) {(m / res[base]['co2_kg_per_task'] - 1):+.1%}")
    (out / f"{tag}_eval.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
