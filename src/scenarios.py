"""ストレステストのシナリオ。評価期間の中の一定時間だけ条件を悪くする。

- spike   : 需要スパイク(Black Friday型)。その間の到着タスクを (1 + extra) 倍にする
- outage  : 拠点停止。指定DCの受け入れ可能台数を frac 倍にする(実行中のタスクはそのまま走り切る)
- res_drop: 悪天候などで再エネが急減。全DCの再エネを frac 倍にする
"""
import numpy as np
import pandas as pd

from .env.workload import WorkloadConfig, generate


def add_spike(workload, start, hours, extra, cfg: WorkloadConfig, seed=99):
    """start〜start+hours の間に、平常時の extra 倍ぶんのタスクを追加した workload を返す。"""
    w = WorkloadConfig(**{**cfg.__dict__, "load_factor": cfg.load_factor * extra, "seed": seed})
    add = generate(start + hours, w)
    add = add[add.arrival_hour >= start].copy()
    add["task_id"] = np.arange(len(add)) + workload.task_id.max() + 1
    return pd.concat([workload, add], ignore_index=True)


def apply_outage(env, dc, start, hours, frac=0.0):
    env.capacity[dc, start:start + hours] *= frac


def apply_res_drop(env, start, hours, frac=0.2):
    env.res_mw[:, start:start + hours] *= frac
