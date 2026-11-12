"""比較用のヒューリスティック方策と、任意の方策でエピソードを回す関数。

方策は policy(env) -> 長さ3の入札(0/1)。環境は「入札したDCのうち最も低炭素で空きのあるDC」に割り当てる。
"""
import numpy as np


def random_policy(rng):
    def act(env):
        b = np.zeros(env.n_agents, int)
        b[rng.integers(env.n_agents)] = 1
        return b
    return act


def round_robin_policy():
    state = {"k": 0}

    def act(env):
        b = np.zeros(env.n_agents, int)
        b[state["k"] % env.n_agents] = 1
        state["k"] += 1
        return b
    return act


def carbon_greedy_policy():
    """全DCが入札する。環境側が空きのある最も低炭素なDCを選ぶので、これが炭素貪欲法になる。"""
    def act(env):
        return np.ones(env.n_agents, int)
    return act


def deferral_greedy_policy(slack_margin_h=2.0):
    """時間シフトつき貪欲法: 炭素強度が直近24時間平均以下のDCだけが入札する。
    締切までの余裕が slack_margin_h を切ったタスクは全DCが入札する(違反を避ける)。"""
    def act(env):
        k, h = env.current_task(), min(env.t, env.T - 1)
        if k.deadline - env.t - k.duration < slack_margin_h:
            return np.ones(env.n_agents, int)
        return (env.ci_obs[:, h] <= env.ci_ma24[:, h]).astype(int)
    return act


def forecast_deferral_policy(slack_margin_h=2.0, margin=0.05):
    """予測を使う待つ貪欲法: 今後6時間の予測平均が今より margin 以上低いDCは入札しない(待つ)。
    締切が近いタスクは全DCが入札する。forecast_obs=True の環境でだけ使える。"""
    def act(env):
        k, h = env.current_task(), min(env.t, env.T - 1)
        if k.deadline - env.t - k.duration < slack_margin_h:
            return np.ones(env.n_agents, int)
        return (env.ci_fc6[:, h] >= env.ci_obs[:, h] * (1 - margin)).astype(int)
    return act


def run_episode(env, policy, start_hour=0, hours=None):
    env.reset(start_hour=start_hour, hours=hours)
    lowest_hits = assigned = 0
    while not env.done:
        h = env.t
        _, _, _, info = env.step(policy(env))
        if info["chosen"] is not None:
            assigned += 1
            lowest_hits += int(env.ci_obs[info["chosen"], h] <= env.ci_obs[:, h].min() + 1e-9)
    s = env.finish()
    s["low_carbon_share"] = lowest_hits / max(1, assigned)
    return s
