"""環境とベースラインの基本動作テスト(APIに接続しない)。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.baselines import carbon_greedy_policy, random_policy, round_robin_policy, run_episode  # noqa: E402
from src.env.datacenter_env import GeoDCEnv  # noqa: E402
from src.env.workload import WorkloadConfig, generate  # noqa: E402


def make_env(load=0.6, hours=168):
    h = np.arange(hours)
    # DC1は夜に低炭素、DC2は昼に低炭素、DC3は中間(順位が時間で入れ替わる)
    envs = [pd.DataFrame({"res_total_mw": np.full(hours, 1.0),
                          "carbon_intensity": 300 + 150 * np.sin(2 * np.pi * (h + s) / 24)}) for s in (0, 12, 6)]
    return GeoDCEnv(envs, generate(hours, WorkloadConfig(load_factor=load)))


def test_shapes():
    env = make_env()
    obs, state = env.reset(start_hour=0)
    assert obs.shape == (3, GeoDCEnv.obs_dim) and state.shape == (GeoDCEnv.state_dim,)


def test_all_tasks_accounted():
    env = make_env()
    s = run_episode(env, random_policy(np.random.default_rng(0)), 0, 168)
    running = sum(len(r) for r in env.running)
    assert s["completed"] + running + s["violations"] == s["n_tasks"]


def test_greedy_beats_round_robin():
    env = make_env(load=0.3)
    g = run_episode(env, carbon_greedy_policy(), 0, 168)
    rr = run_episode(env, round_robin_policy(), 0, 168)
    assert g["co2_g"] < rr["co2_g"]
    assert g["low_carbon_share"] > 0.9


def test_reject_all_causes_violations():
    env = make_env(load=0.3, hours=72)
    s = run_episode(env, lambda e: np.zeros(3, int), 0, 72)
    assert s["violations"] == s["n_tasks"] and s["completed"] == 0


if __name__ == "__main__":
    for f in (test_shapes, test_all_tasks_accounted, test_greedy_beats_round_robin, test_reject_all_causes_violations):
        f()
    print("OK")


def test_fluid_hour_counts_server_hours():
    import numpy as np
    import pandas as pd
    from src.env.datacenter_env import DCConfig, GeoDCEnv
    T = 4
    envs = [pd.DataFrame({"res_total_mw": np.zeros(T), "carbon_intensity": np.full(T, 100.0 * (i + 1))}) for i in range(3)]
    # 0.5時間・6000台のタスクが2件。従来は1時間まるごと占有するので DC1(10000台)に1件しか入らない
    wl = pd.DataFrame({"task_id": [0, 1], "arrival_hour": [0, 0], "servers": [6000, 6000], "duration_h": [0.5, 0.5],
                       "deadline_h": [3.0, 3.0]})
    for fluid, expect in ((False, [1, 1, 0]), (True, [2, 0, 0])):
        env = GeoDCEnv(envs, wl, DCConfig(fluid_hour=fluid, episode_hours=T), seed=0)
        env.reset(start_hour=0, hours=T)
        while not env.done:
            env.step(np.ones(3, int))
        assert env.finish()["assigned"].tolist() == expect
