"""1時間ごとに受け入れ方針を決める版の環境(GeoDCEnv のラッパー)。

タスク1件ごとの入札だと1時間に数十回判断することになり、1エージェントの入札が結果を
変える場面が少なく学習しにくかった(README の追加実験2)。ここでは各DCが1時間に1回だけ
次の3択から方針を選び、その時間のタスクはすべてその方針で入札する。
  0: すべて受け入れる
  1: 締切が近いタスク(余裕 < urgent_h 時間)だけ受け入れる
  2: 受け入れない
割当の仕組み(入札したDCのうち空きがあり最も低炭素なDC)と報酬・排出の計算は GeoDCEnv と同じ。
「待つ貪欲法」は、CIが直近24h平均以下なら0、それ以外は1を選ぶ方策に相当する。

観測(エージェントごとに10次元): 自DCの炭素強度, 再エネ充足率, 使用率, 最も低炭素か, 炭素強度の傾向,
  時刻sin, 時刻cos, 判断待ちタスク数, そのうち締切が近い割合, 判断待ちタスクの台数合計
グローバル状態(16次元): 3拠点の炭素強度・再エネ充足率・使用率・傾向(12) + 時刻sin,cos + タスク数 + 締切が近い割合
"""
import numpy as np

from .datacenter_env import CI_SCALE, GeoDCEnv


class HourlyGeoDCEnv:
    n_agents, obs_dim, state_dim, n_actions = 3, 10, 16, 3

    def __init__(self, base: GeoDCEnv, urgent_h=2.0):
        self.base, self.urgent_h = base, urgent_h
        if base.cfg.forecast_obs:  # 今後6時間の予測と現在の観測値の差を足す
            self.obs_dim, self.state_dim = 11, 19
        self.modes = tuple(base.cfg.hourly_modes)
        if self.modes:  # 余裕のしきい値の段階で方針を選ぶ
            self.n_actions = len(self.modes)
        if base.cfg.cap_obs:  # 受け入れ可能台数の割合を足す
            self.obs_dim, self.state_dim = self.obs_dim + 1, self.state_dim + 3
        if base.cfg.surplus_obs:  # 再エネの余り(今、今後6時間の予測)を足す
            self.obs_dim, self.state_dim = self.obs_dim + 2, self.state_dim + 6

    # Trainer と run_episode が使う属性
    @property
    def t(self):
        return self.base.t

    @property
    def done(self):
        return self.base.done

    @property
    def rng(self):
        return self.base.rng

    def reset(self, start_hour=None, hours=None):
        self.base.reset(start_hour=start_hour, hours=hours)
        return self._observe()

    def _urgent(self, k):
        return k.deadline - self.base.t - k.duration < self.urgent_h

    def _batch(self):
        b = self.base
        return [k for k in b.pending if not (k.cls == 1 and b.cfg.interactive_local)]

    def _observe(self):
        b = self.base
        h = min(b.t, b.T - 1)
        ci = b.ci_obs[:, h] / CI_SCALE
        res = np.clip(b.res_mw[:, h] / b.res_scale, 0, 2)
        util = np.array([b._used(i) / b.cfg.n_servers for i in range(self.n_agents)])
        trend = (b.ci_obs[:, h] - b.ci_ma24[:, h]) / 80.0
        lowest = (ci == ci.min()).astype(float)
        hour = (b.t % 24) / 24
        clock = [np.sin(2 * np.pi * hour), np.cos(2 * np.pi * hour)]
        pend = self._batch()  # エージェントが判断するのはバッチタスクだけ
        n = len(pend)
        urgent = np.mean([self._urgent(k) for k in pend]) if n else 0.0
        load = sum(k.servers for k in pend) / b.cfg.n_servers
        obs = np.stack([[ci[i], res[i], util[i], lowest[i], trend[i], *clock, n / 50, urgent, load]
                        for i in range(self.n_agents)])
        state = np.concatenate([ci, res, util, trend, clock, [n / 50, urgent]])
        if b.ci_fc6 is not None:
            fc = (b.ci_fc6[:, h] - b.ci_obs[:, h]) / 80.0
            obs = np.concatenate([obs, fc[:, None]], axis=1)
            state = np.concatenate([state, fc])
        if b.cfg.cap_obs:
            cap = b.capacity[:, h] / b.cfg.n_servers
            obs = np.concatenate([obs, cap[:, None]], axis=1)
            state = np.concatenate([state, cap])
        if b.res_fc6 is not None:
            p_now = np.array([b._dc_power_mw(i) for i in range(self.n_agents)])
            sur = np.clip((b.res_mw[:, h] - p_now) / b.res_scale, -1, 1)
            sur6 = np.clip((b.res_fc6[:, h] - p_now) / b.res_scale, -1, 1)
            obs = np.concatenate([obs, sur[:, None], sur6[:, None]], axis=1)
            state = np.concatenate([state, sur, sur6])
        return obs.astype(np.float32), state.astype(np.float32)

    def step(self, modes):
        """modes: 長さ3の {0,1,2}。この時間の判断待ちタスクをすべて処理し、次の時間に進む。"""
        b, hour, total = self.base, self.base.t, 0.0
        while not b.done and b.t == hour and b.pending:
            urgent = self._urgent(b.pending[0])
            if urgent and b.cfg.sla_guard:
                bids = np.ones(self.n_agents, int)
            else:
                if self.modes:
                    k = b.pending[0]
                    slack = k.deadline - b.t - k.duration
                    bids = np.array([slack < self.modes[m] for m in modes], int)
                else:
                    bids = np.array([m == 0 or (m == 1 and urgent) for m in modes], int)
            _, r, _, _ = b.step(bids)
            total += r
        return self._observe(), total, b.done, {}

    def finish(self):
        return self.base.finish()


def mode_policy(fn):
    """HourlyGeoDCEnv 用の方策を、モード列を返す関数 fn(env) から作る(評価用)。"""
    return fn


def deferral_modes(env):
    """待つ貪欲法を1時間方策として書いたもの(比較・動作確認用)。"""
    b = env.base
    h = min(b.t, b.T - 1)
    return np.where(b.ci_obs[:, h] <= b.ci_ma24[:, h], 0, 1)
