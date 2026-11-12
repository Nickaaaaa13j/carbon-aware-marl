"""学習済みモデルを使った追加分析の共通部品(2026-10-17 追加)。

train.py の「2023年学習 → 2024年通年評価」(--realistic --hourly --test-env-glob)と同じ評価環境を作り、
ベースライン・学習済みMAPPOを1年分回して、時間ごとの割当と使用率のログを取る。
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .baselines import carbon_greedy_policy, round_robin_policy, run_episode
from .env.datacenter_env import DCConfig, GeoDCEnv
from .env.hourly_env import HourlyGeoDCEnv
from .env.workload import WorkloadConfig, generate
from .marl.mappo import PPOConfig, Trainer
from .train import summarize

ROOT = Path(__file__).resolve().parents[1]

# 主結果の条件 → 学習済みモデルのフォルダ
RUNS = {
    ("0.6", "0.5"): "results/realistic_fluid_xyear_load06",
    ("0.8", "0.5"): "results/realistic_fluid_xyear_load08",
    ("0.6", "0.25"): "results/realistic_fluid_xyear_load06_res025",
    ("0.6", "1.0"): "results/realistic_fluid_xyear_load06_res100",
}


# 拠点の組。"v2" は季節で最も低炭素な拠点が入れ替わる組(Spokane/AVA・Santa Clara/CISO・Charlotte/DUK、config/sites_v2.yaml)
SITESET = {"v1": "data/processed", "v2": "data/processed_v2"}
RUNS_V2 = {("0.6", "0.5"): "results/v2_xyear_load06", ("0.8", "0.5"): "results/v2_xyear_load08"}


def load_envs(year, ci_col="carbon_intensity", sites="v1"):
    es = [pd.read_csv(ROOT / f"{SITESET[sites]}/env_DC{i}_{year}.csv") for i in (1, 2, 3)]
    for e in es:
        e["carbon_intensity"] = e[ci_col]
    return es


def make_eval_env(load, res, seed, trace="", task_servers=400.0, transfer=0.02, vp=5.0, year=2024, offset=1000, sites="v1",
                  interactive=0.5, cap_obs=False, slack=6.0):
    """train.py の評価環境を作る。既定は年をまたぐ評価(2024年、ワークロードと環境の乱数は seed+1000)。
    同じ年の中での評価(2023年の最後の8週間など)は year=2023, offset=0。"""
    tenvs = load_envs(year, sites=sites)
    wcfg = WorkloadConfig.realistic(load_factor=load, seed=seed, interactive_frac=interactive, slack_median_h=slack, trace_csv=trace,
                                    mean_servers_per_task=task_servers)
    tw = WorkloadConfig(**{**wcfg.__dict__, "seed": seed + offset})
    dcfg = DCConfig(episode_hours=168, reward_mode="relative", violation_penalty=vp, extended_obs=False,
                    deadline_shield_h=0.0, res_coverage=res, nominal_util=load, marginal_alloc=False,
                    obs_lag_h=1, obs_noise=0.05, forecast_obs=True, interactive_local=True, fluid_hour=True,
                    transfer_kwh_per_gb=transfer, sla_guard=True, cap_obs=cap_obs)
    env = GeoDCEnv(tenvs, generate(len(tenvs[0]), tw), dcfg, seed=seed + offset)
    return env


def local_policy(slack_margin_h=2.0):
    """炭素を見ない基準: バッチも発生地域のDCで実行する(満杯なら待つ)。締切が近いタスクは全DCが入札する。"""
    def act(env):
        k = env.current_task()
        if k.deadline - env.t - k.duration < slack_margin_h or k.origin < 0:
            return np.ones(env.n_agents, int)
        b = np.zeros(env.n_agents, int)
        b[k.origin] = 1
        return b
    return act


class _Logger:
    """1時間ごとの使用率と、各時間に割り当てたバッチのサーバー台数を記録する。"""

    def __init__(self, env):
        self.env, self.alloc = env, np.zeros((env.T, env.n_agents))

    def wrap_step(self):
        env, orig = self.env, self.env.step

        def step(bids):
            k, h = env.pending[0], env.t
            out = orig(bids)
            ch = out[3]["chosen"]
            if ch is not None and k.cls == 0:
                self.alloc[h, ch] += k.servers * k.duration  # サーバー時間
            return out
        env.step = step
        return orig


def run_logged(env, policy=None, trainer=None, start=0, hours=None):
    """policy(タスクごと)か trainer(1時間方針のMAPPO)で1年回し、要約と時間ごとのログを返す。"""
    hours = hours or env.T
    lg = _Logger(env)
    orig = lg.wrap_step()
    try:
        if trainer is None:
            s = run_episode(env, policy, start_hour=start, hours=hours)
        else:
            he = HourlyGeoDCEnv(env)
            trainer.env = he
            pol = trainer.policy(greedy=True)
            he.reset(start_hour=start, hours=hours)
            while not he.done:
                he.step(pol(he))
            s = he.finish()
            s["low_carbon_share"] = float("nan")
    finally:
        env.step = orig
    util = np.array(env.stats["util_hist"]) if env.stats.get("util_hist") else None
    return s, lg.alloc, util


def load_mappo(run_dir, seed, env, name="mappo_relative_hourly_real_eval0_xyear"):
    he = HourlyGeoDCEnv(env)
    tr = Trainer(he, PPOConfig(algo="mappo", seed=seed, lr=1e-3))
    tr.load(ROOT / run_dir / f"{name}_seed{seed}.pt")
    return tr
