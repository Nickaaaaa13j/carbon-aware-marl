"""ジオ分散DCのマルチエージェント環境(プロジェクトナレッジ 4.2〜4.3 の設計)。

- 1時間ステップ。各時間に到着したタスクを1件ずつ順に判断する(逐次判断+サーバー占有モデル)
- エージェント = 各DC(3つ)。行動は受け入れ(1)/拒否(0)の入札
- 受け入れたDCのうち、空き容量があり現在の炭素強度が最も低いDCがタスクを受け取る
- 誰も受け取れなければ待ち行列に戻り、次の時間に再判断。締切までに終わらなくなったら違反
- 電力: P_DC = 台数 × (P_idle + (P_max − P_idle) × 使用率) × PUE
- 排出: max(0, P_DC − 再エネ出力) × 炭素強度 を1時間ごとに積算
- 報酬(全エージェント共通): 低炭素割当ボーナス − 0.5 × 締切違反数

観測(エージェントごとに7次元、すべて0〜1程度に正規化):
  自DCの炭素強度, 自DCの再エネ充足率, 自DCの使用率, 自DCが3拠点中で最も低炭素か,
  タスクの台数, タスクの実行時間, 締切までの余裕
グローバル状態(クリティック用13次元):
  3拠点の炭素強度・再エネ充足率・使用率(9) + タスク4項目(台数, 実行時間, 余裕, 時刻)
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

CI_SCALE = 800.0  # gCO2/kWh の正規化用


@dataclass
class DCConfig:
    n_servers: int = 10000
    p_idle_w: float = 100.0
    p_max_w: float = 300.0
    pue: tuple = (1.20, 1.40, 1.30)
    violation_penalty: float = 0.5
    episode_hours: int = 168        # 学習時は1週間の窓をランダムに切り出す。評価は8760
    count_idle_power: bool = True   # Falseならアイドル分を除いた「制御可能な」電力だけで排出を数える
    reward_mode: str = "bonus"      # "bonus": ナレッジの低炭素割当ボーナス(同じ時刻の拠点間の比較だけ)
                                    # "emission": 割当時の炭素強度に比例した負の報酬(待って低炭素の時間に回すと得)
    ci_ref: float = 400.0           # emission モードの正規化用の炭素強度 [gCO2/kWh]
                                    # "relative": 直近24時間の3拠点平均より低炭素なら正、高炭素なら負
    res_coverage: float = 0.0       # >0 なら、各DCの再エネの年間平均を「平均使用率 nominal_util のときの
                                    # DC平均電力」のこの割合に拡縮する(電源構成と時間変化は実データのまま)
    nominal_util: float = 0.6
    marginal_alloc: bool = False    # Trueなら割当先を「そのタスクを置いたときに増える系統電力の排出」が最小のDCにする
                                    # (再エネが余っているDCは実質ゼロ排出)。Falseならナレッジどおり炭素強度が最小のDC
    deadline_shield_h: float = 0.0  # >0 なら、締切までの余裕がこの時間を切ったタスクは全DCが強制的に入札する
                                    # (違反を防ぐ安全装置。待つ貪欲法の「余裕2h未満は全入札」と同じ条件)
    extended_obs: bool = False      # Trueなら観測に時刻(sin, cos)と自DCの炭素強度の直近24時間平均との差を足す(10次元)
    # --- 現実寄りの設定(既定値では従来と同じ) ---
    obs_lag_h: int = 0              # 炭素強度は何時間遅れで分かるか(EIA-930は公開に遅れがある。要確認)
    obs_noise: float = 0.0          # 観測する炭素強度の相対誤差(標準偏差)。割当と方策はこの観測値だけを使う
    forecast_obs: bool = False      # Trueなら今後6時間の炭素強度の予測(誤差つき)を観測に足す
    forecast_err: tuple = (0.05, 0.01)  # 予測の相対誤差 = a + b × 先の時間数(要確認)
    forecast_h: int = 6             # 炭素強度の予測を何時間先まで平均するか(2026-10-20 追加。既定は従来どおり6)
    interactive_local: bool = True  # 対話型タスクは発生地域のDCで即実行(満杯なら他のDC)。エージェントは判断しない
    transfer_kwh_per_gb: float = 0.0  # 別地域で実行するときの転送の電力量 [kWh/GB](要確認)
    bandwidth_gbps: float = 10.0    # 転送にかかる時間の計算用。実行時間に足す
    fluid_hour: bool = False        # Trueなら1時間未満のタスクを「サーバー時間」で数える(1時間の中で順に詰めて実行できるとみなす)。
                                    # Falseだと短いタスクも1時間まるごと台数を占有し電力も1時間分かかる(従来の挙動。
                                    # 実効の負荷率が名目の約1.26倍になる)
    sla_guard: bool = False         # Trueなら締切が近いバッチタスクは方策によらず全DCが受け入れる(1時間版で使用)
    hourly_modes: tuple = ()        # 空でなければ1時間版の方針を「締切までの余裕がこの時間未満のタスクだけ受け入れる」の段階にする
                                    # (例: (inf, 12, 6, 2) で4段階。2026-10-19 追加)。空なら従来の3択
    cap_obs: bool = False           # Trueなら観測に各DCの今の受け入れ可能台数の割合を足す(拠点停止が見える、1時間版で使用、2026-10-19 追加)
    surplus_obs: bool = False       # Trueなら観測に各DCの再エネの余り(今と今後6時間の予測)を足す(1時間版で使用、2026-10-17 追加)


@dataclass
class Task:
    task_id: int
    arrival: int
    servers: int
    duration: float
    deadline: float
    cls: int = 0          # 0=バッチ, 1=対話型
    origin: int = -1      # 発生地域(-1なら地域なし)
    data_gb: float = 0.0


@dataclass
class _Running:
    end: float
    servers: int


class GeoDCEnv:
    n_agents = 3
    obs_dim = 7
    state_dim = 13

    def __init__(self, envs, workload, cfg=DCConfig(), seed=0):
        if cfg.extended_obs:
            self.obs_dim, self.state_dim = 10, 16
        """envs: 拠点ごとの DataFrame(列 res_total_mw, carbon_intensity)のリスト"""
        self.cfg = cfg
        self.ci = np.stack([e["carbon_intensity"].to_numpy(float) for e in envs])      # (3, T)
        self.res_mw = np.stack([e["res_total_mw"].to_numpy(float) for e in envs])      # (3, T)
        if cfg.res_coverage > 0:
            # 実データのままだとDC1の水力がDCの最大電力を1年中上回り、DC1が常に排出ゼロになる
            for i in range(len(envs)):
                p_mean = cfg.n_servers * (cfg.p_idle_w + (cfg.p_max_w - cfg.p_idle_w) * cfg.nominal_util) * cfg.pue[i] / 1e6
                self.res_mw[i] *= cfg.res_coverage * p_mean / self.res_mw[i].mean()
        self.T = self.ci.shape[1]
        # 時刻ごとの各DCの受け入れ可能台数(ストレステストで拠点停止を表すときに下げる)
        self.capacity = np.full(self.ci.shape, float(cfg.n_servers))
        # 方策と割当が使う「観測された」炭素強度。排出の計算には実際の値 self.ci を使う
        rng_obs = np.random.default_rng(seed + 7777)
        if cfg.obs_lag_h > 0 or cfg.obs_noise > 0:
            lagged = np.concatenate([np.repeat(self.ci[:, :1], cfg.obs_lag_h, axis=1), self.ci[:, :self.T - cfg.obs_lag_h]], axis=1) \
                if cfg.obs_lag_h > 0 else self.ci.copy()
            self.ci_obs = lagged * (1 + cfg.obs_noise * rng_obs.standard_normal(lagged.shape))
        else:
            self.ci_obs = self.ci
        # 今後6時間の平均炭素強度の予測(誤差は先の時間ほど大きい)
        if cfg.forecast_obs:
            H = cfg.forecast_h
            fut = np.stack([np.roll(self.ci, -k, axis=1) for k in range(1, H + 1)])  # (H, 3, T)
            for k in range(1, H + 1):  # 年末を越える分は最後の値で埋める
                fut[k - 1][:, self.T - k:] = self.ci[:, -1:]
            a, b = cfg.forecast_err
            err = (a + b * np.arange(1, H + 1))[:, None, None] * rng_obs.standard_normal(fut.shape)
            self.ci_fc6 = (fut * (1 + err)).mean(axis=0)  # 名前は従来のまま(forecast_h 時間の平均)
        else:
            self.ci_fc6 = None
        # 今後6時間の平均再エネ出力の予測(炭素強度の予測と同じ誤差)
        if cfg.surplus_obs:
            fut = np.stack([np.roll(self.res_mw, -k, axis=1) for k in range(1, 7)])
            for k in range(1, 7):
                fut[k - 1][:, self.T - k:] = self.res_mw[:, -1:]
            a, b = cfg.forecast_err
            err = (a + b * np.arange(1, 7))[:, None, None] * rng_obs.standard_normal(fut.shape)
            self.res_fc6 = np.clip(fut * (1 + err), 0, None).mean(axis=0)
        else:
            self.res_fc6 = None
        # 直近24時間(当該時刻を含む)の移動平均。過去の観測値だけを使う
        self.ci_ma24 = pd.DataFrame(self.ci_obs.T).rolling(24, min_periods=1).mean().to_numpy().T
        self.workload = workload.sort_values("arrival_hour").reset_index(drop=True)
        self.rng = np.random.default_rng(seed)
        p_max_dc = cfg.n_servers * cfg.p_max_w * max(cfg.pue) / 1e6
        self.res_scale = p_max_dc  # 再エネ出力をDC最大電力で割って充足率にする

    # ---------- エピソード管理 ----------
    def reset(self, start_hour=None, hours=None):
        hours = hours or self.cfg.episode_hours
        if start_hour is None:
            start_hour = int(self.rng.integers(0, max(1, self.T - hours)))
        self.t0, self.t_end, self.t = start_hour, min(self.T, start_hour + hours), start_hour
        w = self.workload
        sel = w[(w.arrival_hour >= self.t0) & (w.arrival_hour < self.t_end)]
        has = {c: c in sel.columns for c in ("cls", "origin", "data_gb")}
        self.tasks_by_hour = {h: [Task(int(r.task_id), int(r.arrival_hour), int(r.servers), float(r.duration_h),
                                       float(r.deadline_h), int(r.cls) if has["cls"] else 0,
                                       int(r.origin) if has["origin"] else -1,
                                       float(r.data_gb) if has["data_gb"] else 0.0) for r in g.itertuples()]
                              for h, g in sel.groupby("arrival_hour")}
        self.running = [[] for _ in range(self.n_agents)]
        self.queue, self.pending = [], []
        self.stats = {"co2_g": 0.0, "energy_mwh": 0.0, "grid_mwh": 0.0, "violations": 0, "completed": 0,
                      "assigned": np.zeros(self.n_agents, int), "n_tasks": len(sel), "util_hist": [],
                      "transfer_g": 0.0, "moved": 0,
                      "n_interactive": int(sel["cls"].sum()) if "cls" in sel.columns else 0, "violations_interactive": 0}
        self._start_hour()
        return self._observe()

    def _start_hour(self):
        """新しい時間に入る: 終わったタスクを解放し、待ち行列と新着タスクを判断待ちに並べる。"""
        while self.t < self.t_end:
            for i in range(self.n_agents):
                done = [r for r in self.running[i] if r.end <= self.t]
                self.stats["completed"] += len(done)
                self.running[i] = [r for r in self.running[i] if r.end > self.t]
            self.pending = self.queue + self.tasks_by_hour.get(self.t, [])
            self.queue = []
            # 対話型タスクを先に処理する(実際のクラスタでも遅延に厳しい仕事を優先する)。バッチ同士の順番はそのまま
            self.pending.sort(key=lambda k: -k.cls)
            self._drop_expired()
            if self.pending:
                return
            self._account_hour()
            self.t += 1

    def _drop_expired(self):
        ok = [k for k in self.pending if self.t + k.duration <= k.deadline]
        self.stats["violations"] += len(self.pending) - len(ok)
        self.stats["violations_interactive"] += sum(k.cls == 1 for k in self.pending) - sum(k.cls == 1 for k in ok)
        self._step_violations = getattr(self, "_step_violations", 0) + len(self.pending) - len(ok)
        self.pending = ok

    def _used(self, i):
        if self.cfg.fluid_hour:  # 今の1時間 [t, t+1) に使うサーバー時間
            return sum(r.servers * min(1.0, r.end - self.t) for r in self.running[i])
        return sum(r.servers for r in self.running[i])

    def _need(self, task):
        return task.servers * min(1.0, task.duration) if self.cfg.fluid_hour else task.servers

    def _dc_power_mw(self, i, extra_servers=0):
        c = self.cfg
        util = min(1.0, (self._used(i) + extra_servers) / c.n_servers)
        idle = c.p_idle_w if c.count_idle_power else 0.0
        return c.n_servers * (idle + (c.p_max_w - c.p_idle_w) * util) * c.pue[i] / 1e6

    def _marginal_g(self, i, task):
        """タスクを置いたときに、この1時間で増える系統からの購入電力 × 炭素強度 [g]。"""
        h = self.t
        before = max(0.0, self._dc_power_mw(i) - self.res_mw[i, h])
        after = max(0.0, self._dc_power_mw(i, self._need(task)) - self.res_mw[i, h])
        return (after - before) * 1000 * self.ci_obs[i, h]

    def _transfer(self, i, task):
        """別地域で実行するときの転送の排出 [g] と転送時間 [h]。発生地域と実行先の炭素強度の平均で数える。"""
        if task.origin < 0 or task.origin == i or task.data_gb <= 0:
            return 0.0, 0.0
        h = self.t
        kwh = task.data_gb * self.cfg.transfer_kwh_per_gb
        g = kwh * 0.5 * (self.ci[i, h] + self.ci[task.origin, h])
        hours = task.data_gb * 8 / self.cfg.bandwidth_gbps / 3600
        return g, hours

    def _alloc_key(self, i, task):
        """割当先の選び方。観測された炭素強度だけを使う(実際の値は知らない)。
        転送コストがあるときは「タスクの消費電力量 × 炭素強度 + 転送の排出の見積もり」が最小のDC。"""
        h = self.t
        if self.cfg.marginal_alloc:
            return (self._marginal_g(i, task), self.ci_obs[i, h])
        if self.cfg.transfer_kwh_per_gb > 0 and task.origin >= 0:
            c = self.cfg
            kwh = task.servers * (c.p_max_w - c.p_idle_w) * task.duration * c.pue[i] / 1000
            tr = 0.0 if i == task.origin else task.data_gb * c.transfer_kwh_per_gb * 0.5 * (self.ci_obs[i, h] + self.ci_obs[task.origin, h])
            return kwh * self.ci_obs[i, h] + tr
        return self.ci_obs[i, h]

    def _account_hour(self):
        """現在の時間の電力と排出を積算する。"""
        c, h = self.cfg, self.t
        for i in range(self.n_agents):
            util = min(1.0, self._used(i) / c.n_servers)
            idle = c.p_idle_w if c.count_idle_power else 0.0
            p_mw = c.n_servers * (idle + (c.p_max_w - c.p_idle_w) * util) * c.pue[i] / 1e6
            grid = max(0.0, p_mw - self.res_mw[i, h])
            self.stats["energy_mwh"] += p_mw
            self.stats["grid_mwh"] += grid
            self.stats["co2_g"] += grid * 1000 * self.ci[i, h]  # MWh→kWh × gCO2/kWh
        self.stats["util_hist"].append([self._used(i) / c.n_servers for i in range(self.n_agents)])

    # ---------- 観測 ----------
    def _features(self):
        h = min(self.t, self.T - 1)
        ci = self.ci_obs[:, h] / CI_SCALE
        res = np.clip(self.res_mw[:, h] / self.res_scale, 0, 2)
        util = np.array([self._used(i) / self.cfg.n_servers for i in range(self.n_agents)])
        return ci, res, util

    def _task_features(self):
        k = self.pending[0] if self.pending else None
        if k is None:
            return np.zeros(3)
        return np.array([k.servers / 5000, k.duration / 24, (k.deadline - self.t - k.duration) / 24])

    def _observe(self):
        ci, res, util = self._features()
        task = self._task_features()
        lowest = (ci == ci.min()).astype(float)
        obs = np.stack([np.concatenate([[ci[i], res[i], util[i], lowest[i]], task]) for i in range(self.n_agents)])
        hour = (self.t % 24) / 24
        if self.cfg.extended_obs:
            h = min(self.t, self.T - 1)
            # 差は数十 gCO2/kWh 程度なので、他の特徴量と同じく ±1 程度になるよう 80 で割る
            trend = (self.ci_obs[:, h] - self.ci_ma24[:, h]) / 80.0
            clock = np.array([np.sin(2 * np.pi * hour), np.cos(2 * np.pi * hour)])
            obs = np.concatenate([obs, np.tile(clock, (self.n_agents, 1)), trend[:, None]], axis=1)
            state = np.concatenate([ci, res, util, task, [hour], trend])
            return obs.astype(np.float32), state.astype(np.float32)
        state = np.concatenate([ci, res, util, task, [hour]])
        return obs.astype(np.float32), state.astype(np.float32)

    @property
    def done(self):
        return self.t >= self.t_end

    def current_task(self):
        return self.pending[0] if self.pending else None

    # ---------- 1件の判断 ----------
    def step(self, bids):
        """bids: 長さ3の0/1配列。戻り値: (obs, state), reward, done, info"""
        self._step_violations = 0
        task = self.pending.pop(0)
        if self.cfg.deadline_shield_h > 0 and task.deadline - self.t - task.duration < self.cfg.deadline_shield_h:
            bids = np.ones(self.n_agents, int)
        h = self.t
        fits = [i for i in range(self.n_agents) if self._used(i) + self._need(task) <= self.capacity[i, h]]
        auto = task.cls == 1 and self.cfg.interactive_local
        if auto:
            # 対話型: 発生地域のDCで即実行。満杯なら空きのある他のDC(遅延は増えるが落とさない)
            free = [task.origin] if task.origin in fits else fits
        else:
            free = [i for i in fits if bids[i]]
        reward, chosen = 0.0, None
        if free:
            chosen = min(free, key=lambda i: self._alloc_key(i, task))
            tr_g, tr_h = self._transfer(chosen, task)
            if tr_g > 0 or tr_h > 0:
                self.stats["co2_g"] += tr_g
                self.stats["transfer_g"] += tr_g
                self.stats["moved"] += 1
            if not auto and self.cfg.reward_mode == "marginal":
                dp = self._dc_power_mw(chosen, self._need(task)) - self._dc_power_mw(chosen)
                eff_ci = self._marginal_g(chosen, task) / max(dp * 1000, 1e-9)
            self.running[chosen].append(_Running(end=h + task.duration + tr_h, servers=task.servers))
            self.stats["assigned"][chosen] += 1
            ci_now = self.ci_obs[:, h]
            if auto:
                pass  # エージェントの判断ではないので報酬に入れない
            elif self.cfg.reward_mode == "relative":
                reward += (self.ci_ma24[:, h].mean() - ci_now[chosen]) / self.cfg.ci_ref
                if tr_g > 0:  # 転送の排出も、同じ尺度(1kWhあたり)に直して差し引く
                    c = self.cfg
                    kwh = task.servers * (c.p_max_w - c.p_idle_w) * task.duration * c.pue[chosen] / 1000
                    reward -= tr_g / max(kwh, 1e-6) / self.cfg.ci_ref
            elif self.cfg.reward_mode == "marginal":
                # relative と同じ形で、割当先の炭素強度の代わりに再エネの余りを考えた実効の炭素強度を使う
                reward += (self.ci_ma24[:, h].mean() - eff_ci) / self.cfg.ci_ref
                if tr_g > 0:
                    c = self.cfg
                    kwh = task.servers * (c.p_max_w - c.p_idle_w) * task.duration * c.pue[chosen] / 1000
                    reward -= tr_g / max(kwh, 1e-6) / self.cfg.ci_ref
            elif self.cfg.reward_mode == "emission":
                # 割当先の今の炭素強度が基準値と同じなら −1(基準より低炭素なら損失が小さい)
                reward -= ci_now[chosen] / self.cfg.ci_ref
            else:
                spread = ci_now.max() - ci_now.min()
                # 低炭素割当ボーナス: 最も低炭素なDCなら1、最も高炭素なDCなら0
                reward += 1.0 if spread < 1e-9 else (ci_now.max() - ci_now[chosen]) / spread
        else:
            self.queue.append(task)
        if not self.pending:
            self._account_hour()
            self.t += 1
            self._start_hour()
        reward -= self.cfg.violation_penalty * self._step_violations
        return self._observe(), reward, self.done, {"chosen": chosen}

    def finish(self):
        """エピソード終了時: 走行中のタスクは完了扱い、待ち行列に残ったタスクは違反扱い。"""
        self.stats["violations"] += len(self.queue) + len(self.pending)
        self.stats["violations_interactive"] += sum(k.cls == 1 for k in self.queue + self.pending)
        self.queue, self.pending = [], []
        s = dict(self.stats)
        util = np.array(s.pop("util_hist")) if self.stats["util_hist"] else np.zeros((1, 3))
        s["dvr"] = s["violations"] / max(1, s["n_tasks"])
        nb = s["n_tasks"] - s["n_interactive"]
        s["dvr_batch"] = (s["violations"] - s["violations_interactive"]) / max(1, nb)
        s["dvr_interactive"] = s["violations_interactive"] / max(1, s["n_interactive"])
        s["util_std"] = float(util.mean(axis=0).std())
        s["low_carbon_share"] = None  # baselines.run_episode で計算
        return s
