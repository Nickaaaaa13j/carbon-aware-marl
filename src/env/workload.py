"""合成ワークロードの生成。

プロトタイプ(1か月1,500タスク)は負荷が軽すぎて全タスクが1拠点に集まった。
ここでは load_factor(3拠点合計の容量に対する平均使用率)で負荷を指定し、
1拠点だけでは捌けない負荷を作れるようにする。

現実寄りの設定(WorkloadConfig.realistic):
- タスクを2種類に分ける。対話型(interactive): 発生地域のDCですぐ実行する必要があり、時間も場所も動かせない。
  バッチ型(batch): 締切までなら待てるし、別の地域のDCに移せる
- 実行時間・締切までの余裕は裾の重い対数正規分布(短いタスクが多く、まれに長いタスク)
- 各タスクに発生地域(origin)と転送データ量(GB)を持たせる。別地域で実行すると転送の電力と時間がかかる
- 到着率に昼夜と平日/週末の変動を入れる
数値(対話型の割合、分布のパラメータ、データ量)は公開トレースの傾向に合わせた仮の値(要確認)。
実トレース(Alibaba 2018、Google 2019 など)に置き換えるときは同じ列を持つ DataFrame を作ればよい。
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class WorkloadConfig:
    load_factor: float = 0.6        # 3拠点合計の容量に対する平均使用率
    total_servers: int = 30000
    mean_servers_per_task: float = 400.0   # 1タスクが占有するサーバー台数の平均
    mean_duration_h: float = 2.0
    slack_h: tuple = (2.0, 24.0)    # 締切までの余裕(到着から実行時間を引いた分)の範囲
    diurnal_amp: float = 0.3        # 昼夜の到着率の変動幅
    seed: int = 0
    # --- 現実寄りの設定(既定値では従来と同じ) ---
    interactive_frac: float = 0.0   # 対話型タスクの割合(タスク数)
    heavy_tail: bool = False        # True: 実行時間と余裕を対数正規分布にする
    slack_median_h: float = 6.0     # heavy_tail のときの余裕の中央値
    weekly_amp: float = 0.0         # 週末の到着率の減少幅
    origin_weights: tuple = (1 / 3, 1 / 3, 1 / 3)  # 発生地域(DC1〜3の地域)の比率
    data_gb_median: float = 0.0     # 1タスクの転送データ量の中央値 [GB]。0なら転送なし
    trace_csv: str = ""             # 実トレースのジョブ分布(列 duration_h, cores)。指定すると実行時間と規模をここから抜き出す
    trace_min_h: float = 5 / 60     # これより短いジョブは除く(Alibaba 2018 では5分以上のジョブがコア時間の約92%)

    @classmethod
    def realistic(cls, load_factor=0.5, seed=0, **kw):
        base = dict(load_factor=load_factor, seed=seed, interactive_frac=0.5, heavy_tail=True,
                    mean_duration_h=2.0, slack_median_h=6.0, weekly_amp=0.15, data_gb_median=20.0)
        base.update(kw)
        return cls(**base)


def _rate(hours, base_rate, cfg):
    rate = base_rate * (1 + cfg.diurnal_amp * np.sin(2 * np.pi * (hours % 24 - 8) / 24))
    if cfg.weekly_amp > 0:  # 1/1/2023は日曜。0=日曜として土日を減らす
        dow = (hours // 24) % 7
        rate = rate * np.where((dow == 0) | (dow == 6), 1 - cfg.weekly_amp, 1 + cfg.weekly_amp * 2 / 5)
    return rate


def generate(n_hours, cfg=WorkloadConfig()):
    """列: task_id, arrival_hour, servers, duration_h, deadline_h, cls(0=バッチ, 1=対話型), origin, data_gb"""
    rng = np.random.default_rng(cfg.seed)
    if cfg.trace_csv:
        return _generate_from_trace(n_hours, cfg, rng)
    # 平均同時使用台数 = 到着率 × 平均台数 × 平均実行時間 = load_factor × total_servers
    base_rate = cfg.load_factor * cfg.total_servers / (cfg.mean_servers_per_task * cfg.mean_duration_h)
    hours = np.arange(n_hours)
    counts = rng.poisson(_rate(hours, base_rate, cfg))
    arrival = np.repeat(hours, counts)
    n = len(arrival)
    servers = np.clip(rng.lognormal(np.log(cfg.mean_servers_per_task) - 0.5, 1.0, n), 10, 5000).round()
    if cfg.heavy_tail:
        # 対数正規(σ=1.2)で平均が mean_duration_h になるように中央値を決める
        sig = 1.2
        duration = np.clip(rng.lognormal(np.log(cfg.mean_duration_h) - sig ** 2 / 2, sig, n), 0.1, 48).round(2)
        slack = np.clip(rng.lognormal(np.log(cfg.slack_median_h), 1.0, n), 1.0, 72)
    else:
        duration = np.clip(rng.exponential(cfg.mean_duration_h, n), 0.25, 24).round(2)
        slack = rng.uniform(*cfg.slack_h, n)
    cls = (rng.random(n) < cfg.interactive_frac).astype(int)
    slack = np.where(cls == 1, 0.5, slack)  # 対話型はその時間内に始める必要がある
    origin = rng.choice(3, size=n, p=np.array(cfg.origin_weights) / np.sum(cfg.origin_weights))
    data_gb = (np.clip(rng.lognormal(np.log(cfg.data_gb_median), 1.0, n), 0.1, 2000).round(1)
               if cfg.data_gb_median > 0 else np.zeros(n))
    return pd.DataFrame({
        "task_id": np.arange(n), "arrival_hour": arrival, "servers": servers.astype(int),
        "duration_h": duration, "deadline_h": arrival + duration + slack,
        "cls": cls, "origin": origin, "data_gb": data_gb,
    })


def _generate_from_trace(n_hours, cfg, rng):
    """実行時間と規模を実トレースのジョブから復元抽出する。規模は平均が mean_servers_per_task になるよう比例で換算
    (トレースのクラスタとこのシミュレータのDCは規模が違うため)。到着の変動・締切・種類・地域は合成と同じ。"""
    jobs = pd.read_csv(cfg.trace_csv)
    jobs = jobs[(jobs.duration_h >= cfg.trace_min_h) & (jobs.duration_h <= 48)]
    size = np.clip(jobs.cores.to_numpy() * cfg.mean_servers_per_task / jobs.cores.mean(), 1, 5000).round()
    dur = jobs.duration_h.to_numpy()
    # 上限で切った後の「1ジョブあたりのサーバー時間」の平均から、目標の負荷率になる到着率を決める
    base_rate = cfg.load_factor * cfg.total_servers / np.mean(size * dur)
    hours = np.arange(n_hours)
    counts = rng.poisson(_rate(hours, base_rate, cfg))
    arrival = np.repeat(hours, counts)
    n = len(arrival)
    idx = rng.integers(0, len(jobs), n)
    duration = dur[idx].round(3)
    servers = size[idx]
    slack = np.clip(rng.lognormal(np.log(cfg.slack_median_h), 1.0, n), 1.0, 72)
    cls = (rng.random(n) < cfg.interactive_frac).astype(int)
    slack = np.where(cls == 1, 0.5, slack)
    origin = rng.choice(3, size=n, p=np.array(cfg.origin_weights) / np.sum(cfg.origin_weights))
    data_gb = (np.clip(rng.lognormal(np.log(cfg.data_gb_median), 1.0, n), 0.1, 2000).round(1)
               if cfg.data_gb_median > 0 else np.zeros(n))
    return pd.DataFrame({
        "task_id": np.arange(n), "arrival_hour": arrival, "servers": servers.astype(int),
        "duration_h": duration, "deadline_h": arrival + duration + slack,
        "cls": cls, "origin": origin, "data_gb": data_gb,
    })
