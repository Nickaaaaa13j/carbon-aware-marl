"""MAPPO(各DCに個別のアクター + 共有の中央クリティック、CTDE)と、比較用の単一エージェントPPO。

- mappo: アクター i は自DCの7次元観測から「受け入れ/拒否」を出す。クリティックは13次元のグローバル状態
- ppo  : 1つの中央エージェントがグローバル状態から {DC1, DC2, DC3, 見送り} の4択を出す
どちらも報酬は環境の共通報酬(低炭素割当ボーナス − 0.5 × 締切違反数)。
"""
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical


@dataclass
class PPOConfig:
    algo: str = "mappo"       # "mappo" または "ppo"
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    lr: float = 3e-4
    epochs: int = 4
    minibatch: int = 2048
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    hidden: int = 64
    seed: int = 0


def mlp(n_in, n_out, hidden):
    return nn.Sequential(nn.Linear(n_in, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                         nn.Linear(hidden, n_out))


class Agent(nn.Module):
    def __init__(self, n_agents, obs_dim, state_dim, cfg, n_actions=2):
        super().__init__()
        self.cfg, self.n_agents = cfg, n_agents
        if cfg.algo == "mappo":
            self.actors = nn.ModuleList([mlp(obs_dim, n_actions, cfg.hidden) for _ in range(n_agents)])
        else:
            # 中央PPO: タスク単位なら {DC1, DC2, DC3, 見送り}、1時間方針なら3拠点の方針の組 (3^3=27通り)
            self.n_actions = n_actions
            n_out = n_agents + 1 if n_actions == 2 else n_actions ** n_agents
            self.actors = nn.ModuleList([mlp(state_dim, n_out, cfg.hidden)])
        self.critic = mlp(state_dim, 1, cfg.hidden)

    def dists(self, obs, state):
        """obs: (B, n_agents, obs_dim), state: (B, state_dim) → Categorical のリスト"""
        if self.cfg.algo == "mappo":
            return [Categorical(logits=a(obs[:, i])) for i, a in enumerate(self.actors)]
        return [Categorical(logits=self.actors[0](state))]

    def to_bids(self, actions):
        """方策の出力を環境への入札(長さ n_agents の0/1)に変換する。"""
        if self.cfg.algo == "mappo":
            return actions.astype(int)
        if self.n_actions > 2:  # 27通りの番号を3拠点の方針に戻す
            k, modes = int(actions[0]), []
            for _ in range(self.n_agents):
                modes.append(k % self.n_actions)
                k //= self.n_actions
            return np.array(modes, int)
        bids = np.zeros(self.n_agents, int)
        if actions[0] < self.n_agents:  # 最後の行動は「見送り」
            bids[actions[0]] = 1
        return bids

    @torch.no_grad()
    def act(self, obs, state, greedy=False):
        o, s = torch.as_tensor(obs)[None], torch.as_tensor(state)[None]
        ds = self.dists(o, s)
        a = torch.stack([d.probs.argmax(-1) if greedy else d.sample() for d in ds], -1)
        logp = torch.stack([d.log_prob(a[:, k]) for k, d in enumerate(ds)], -1).sum(-1)
        return a[0].numpy(), float(logp[0]), float(self.critic(s)[0, 0])


class Trainer:
    def __init__(self, env, cfg=PPOConfig()):
        torch.manual_seed(cfg.seed)
        self.env, self.cfg = env, cfg
        self.agent = Agent(env.n_agents, env.obs_dim, env.state_dim, cfg, getattr(env, "n_actions", 2))
        self.opt = torch.optim.Adam(self.agent.parameters(), lr=cfg.lr)

    def collect(self, start_hour=None, hours=None):
        env, buf = self.env, {k: [] for k in ("obs", "state", "act", "logp", "val", "rew", "done", "hour")}
        obs, state = env.reset(start_hour=start_hour, hours=hours)
        while not env.done:
            a, logp, v = self.agent.act(obs, state)
            hour = env.t
            (obs2, state2), r, done, _ = env.step(self.agent.to_bids(a))
            for k, x in zip(buf, (obs, state, a, logp, v, r, done, hour)):
                buf[k].append(x)
            obs, state = obs2, state2
        stats = env.finish()
        return {k: np.array(v) for k, v in buf.items()}, stats

    def gae(self, b):
        """割引は判断1回ごとではなく経過時間(時間単位)で行う。
        1時間に数十件の判断があるため、判断ごとに γ=0.99 で割り引くと、数時間後の締切違反
        ペナルティがほぼ0に割り引かれ、「全部拒否」が最適に見えてしまう(2026-10-09 に確認)。"""
        c, T = self.cfg, len(b["rew"])
        adv, last = np.zeros(T, np.float32), 0.0
        for t in reversed(range(T)):
            nonterm = 0.0 if b["done"][t] else 1.0
            nxt = b["val"][t + 1] if t + 1 < T else 0.0
            dh = b["hour"][t + 1] - b["hour"][t] if t + 1 < T else 1
            g = c.gamma ** dh
            delta = b["rew"][t] + g * nxt * nonterm - b["val"][t]
            last = delta + g * c.gae_lambda ** dh * nonterm * last
            adv[t] = last
        return adv, adv + b["val"]

    def update(self, b):
        c = self.cfg
        adv, ret = self.gae(b)
        obs = torch.as_tensor(b["obs"], dtype=torch.float32)
        state = torch.as_tensor(b["state"], dtype=torch.float32)
        act = torch.as_tensor(b["act"])
        old_logp = torch.as_tensor(b["logp"], dtype=torch.float32)
        adv_t = torch.as_tensor((adv - adv.mean()) / (adv.std() + 1e-8))
        ret_t = torch.as_tensor(ret, dtype=torch.float32)
        n = len(adv)
        for _ in range(c.epochs):
            for idx in torch.randperm(n).split(c.minibatch):
                ds = self.agent.dists(obs[idx], state[idx])
                logp = torch.stack([d.log_prob(act[idx, k]) for k, d in enumerate(ds)], -1).sum(-1)
                ent = torch.stack([d.entropy() for d in ds], -1).sum(-1).mean()
                ratio = (logp - old_logp[idx]).exp()
                pg = -torch.min(ratio * adv_t[idx], ratio.clamp(1 - c.clip, 1 + c.clip) * adv_t[idx]).mean()
                v = self.agent.critic(state[idx]).squeeze(-1)
                loss = pg + c.value_coef * ((v - ret_t[idx]) ** 2).mean() - c.entropy_coef * ent
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.agent.parameters(), c.max_grad_norm)
                self.opt.step()

    def policy(self, greedy=True):
        """baselines.run_episode に渡せる方策関数。"""
        def act(env):
            obs, state = env._observe()  # HourlyGeoDCEnv でも同じ
            a, _, _ = self.agent.act(obs, state, greedy=greedy)
            return self.agent.to_bids(a)
        return act

    def save(self, path):
        torch.save({"cfg": self.cfg.__dict__, "state_dict": self.agent.state_dict()}, path)

    def load(self, path):
        ck = torch.load(path, map_location="cpu")
        self.agent.load_state_dict(ck["state_dict"])
