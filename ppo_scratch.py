"""From-scratch PyTorch implementation of Proximal Policy Optimization (PPO-Clip)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import random
from typing import Sequence

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def layer_init(layer: nn.Linear, std: float = np.sqrt(2.0), bias_const: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class ActorCritic(nn.Module):
    """Separate MLP actor and critic networks for discrete-action environments."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden_dim)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_dim, 1), std=1.0),
        )
        self.actor = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden_dim)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_dim, act_dim), std=0.01),
        )

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)

    def get_action_and_value(
        self, obs: torch.Tensor, action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.actor(obs)
        dist = Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), self.get_value(obs)


@dataclass
class PPOConfig:
    env_id: str = "CartPole-v1"
    seed: int = 42
    total_timesteps: int = 100_000
    rollout_steps: int = 1024
    num_minibatches: int = 16
    update_epochs: int = 4
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5


def compute_gae(
    rewards: torch.Tensor,
    dones: torch.Tensor,
    values: torch.Tensor,
    next_value: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Generalized Advantage Estimation (GAE) and bootstrapped returns."""
    steps = rewards.shape[0]
    advantages = torch.zeros_like(rewards)
    last_gae = torch.zeros((), dtype=rewards.dtype, device=rewards.device)
    for t in reversed(range(steps)):
        next_non_terminal = 1.0 - dones[t]
        next_val = next_value if t == steps - 1 else values[t + 1]
        delta = rewards[t] + gamma * next_val * next_non_terminal - values[t]
        last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
        advantages[t] = last_gae
    returns = advantages + values
    return advantages, returns


def evaluate_policy(
    model: ActorCritic, env_id: str, episodes: int = 20, seed: int = 1000
) -> list[float]:
    """Run deterministic policy rollouts and return episode rewards."""
    env = gym.make(env_id)
    ep_rewards: list[float] = []
    model.eval()
    with torch.no_grad():
        for ep in range(episodes):
            obs, _ = env.reset(seed=seed + ep)
            done = False
            total_r = 0.0
            while not done:
                obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
                action = torch.argmax(model.actor(obs_t), dim=-1).item()
                obs, reward, terminated, truncated, _ = env.step(action)
                total_r += float(reward)
                done = terminated or truncated
            ep_rewards.append(total_r)
    env.close()
    model.train()
    return ep_rewards


def train_ppo(cfg: PPOConfig) -> tuple[ActorCritic, dict[str, float]]:
    """Train PPO-Clip from scratch on a discrete-action Gymnasium environment."""
    set_seed(cfg.seed)
    env = gym.make(cfg.env_id)
    obs_dim = int(np.prod(env.observation_space.shape))
    act_dim = int(env.action_space.n)

    model = ActorCritic(obs_dim, act_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, eps=1e-5)

    num_updates = cfg.total_timesteps // cfg.rollout_steps
    batch_size = cfg.rollout_steps
    minibatch_size = batch_size // cfg.num_minibatches

    obs_np, _ = env.reset(seed=cfg.seed)
    obs = torch.as_tensor(obs_np, dtype=torch.float32)

    recent_returns: list[float] = []
    ep_ret = 0.0
    last_kl = 0.0
    last_clipfrac = 0.0
    last_vloss = 0.0

    for update in range(1, num_updates + 1):
        obs_buf = torch.zeros((batch_size, obs_dim), dtype=torch.float32)
        act_buf = torch.zeros(batch_size, dtype=torch.long)
        logp_buf = torch.zeros(batch_size, dtype=torch.float32)
        rew_buf = torch.zeros(batch_size, dtype=torch.float32)
        done_buf = torch.zeros(batch_size, dtype=torch.float32)
        val_buf = torch.zeros(batch_size, dtype=torch.float32)

        for step in range(batch_size):
            obs_buf[step] = obs
            with torch.no_grad():
                action, logprob, _, value = model.get_action_and_value(obs.unsqueeze(0))
            act_buf[step] = action.squeeze(0)
            logp_buf[step] = logprob.squeeze(0)
            val_buf[step] = value.squeeze(0)

            next_obs_np, reward, terminated, truncated, _ = env.step(int(action.item()))
            done = terminated or truncated
            rew_buf[step] = float(reward)
            done_buf[step] = float(done)
            ep_ret += float(reward)

            if done:
                recent_returns.append(ep_ret)
                ep_ret = 0.0
                next_obs_np, _ = env.reset()
            obs = torch.as_tensor(next_obs_np, dtype=torch.float32)

        with torch.no_grad():
            next_val = model.get_value(obs.unsqueeze(0)).squeeze(0)
        advantages, returns = compute_gae(
            rew_buf, done_buf, val_buf, next_val, cfg.gamma, cfg.gae_lambda
        )

        inds = np.arange(batch_size)
        clipfracs: list[float] = []
        for _ in range(cfg.update_epochs):
            np.random.shuffle(inds)
            for start in range(0, batch_size, minibatch_size):
                mb_inds = inds[start : start + minibatch_size]
                _, new_logp, entropy, new_val = model.get_action_and_value(
                    obs_buf[mb_inds], act_buf[mb_inds]
                )
                logratio = new_logp - logp_buf[mb_inds]
                ratio = logratio.exp()

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - logratio).mean().item()
                    clipfracs.append(((ratio - 1.0).abs() > cfg.clip_coef).float().mean().item())

                mb_adv = advantages[mb_inds]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                v_loss = 0.5 * ((new_val - returns[mb_inds]) ** 2).mean()
                ent_loss = entropy.mean()
                loss = pg_loss - cfg.ent_coef * ent_loss + cfg.vf_coef * v_loss

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                optimizer.step()

                last_kl = approx_kl
                last_vloss = float(v_loss.item())
        last_clipfrac = float(np.mean(clipfracs))

        if update % 20 == 0 or update == num_updates:
            mean_train = float(np.mean(recent_returns[-10:])) if recent_returns else 0.0
            print(
                f"update={update:3d}/{num_updates} steps={update*batch_size:6d} "
                f"train_rew_10={mean_train:6.1f} approx_kl={last_kl:.4f} "
                f"clipfrac={last_clipfrac:.3f} v_loss={last_vloss:.3f}"
            )

    env.close()
    eval_rewards = evaluate_policy(model, cfg.env_id, episodes=20, seed=cfg.seed + 1000)
    summary = {
        "eval_mean_reward": float(np.mean(eval_rewards)),
        "eval_std_reward": float(np.std(eval_rewards)),
        "eval_min_reward": float(np.min(eval_rewards)),
        "eval_max_reward": float(np.max(eval_rewards)),
        "final_approx_kl": last_kl,
        "final_clipfrac": last_clipfrac,
        "final_value_loss": last_vloss,
    }
    return model, summary


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train from-scratch PyTorch PPO-Clip.")
    parser.add_argument("--env", default="CartPole-v1")
    parser.add_argument("--timesteps", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-path", default="ppo_scratch_cartpole.pt")
    args = parser.parse_args(argv)

    cfg = PPOConfig(env_id=args.env, total_timesteps=args.timesteps, seed=args.seed)
    model, summary = train_ppo(cfg)
    torch.save(model.state_dict(), args.save_path)
    print(
        f"Eval (20 deterministic episodes): mean={summary['eval_mean_reward']:.1f} "
        f"+/- {summary['eval_std_reward']:.1f} "
        f"[{summary['eval_min_reward']:.1f}, {summary['eval_max_reward']:.1f}]"
    )


if __name__ == "__main__":
    main()
