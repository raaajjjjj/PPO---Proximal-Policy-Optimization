"""PyTorch CNN-based Deep Q-Network (DQN) with experience replay and fixed target updates."""

from __future__ import annotations

from dataclasses import dataclass
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class AtariCNNQNetwork(nn.Module):
    """Nature-DQN convolutional Q-network for stacked grayscale frames (C, 84, 84)."""

    def __init__(self, in_channels: int, num_actions: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Linear(64 * 7 * 7, 512),
            nn.ReLU(),
            nn.Linear(512, num_actions),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = obs.float() / 255.0 if obs.dtype == torch.uint8 else obs.float()
        return self.head(self.conv(x))


class ReplayBuffer:
    """Fixed-capacity ring buffer storing frame transitions for off-policy TD updates."""

    def __init__(self, capacity: int, obs_shape: tuple[int, ...], seed: int = 42) -> None:
        self.capacity = capacity
        self.obs = np.zeros((capacity, *obs_shape), dtype=np.uint8)
        self.next_obs = np.zeros((capacity, *obs_shape), dtype=np.uint8)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.pos = 0
        self.size = 0
        self._rng = random.Random(seed)

    def add(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
    ) -> None:
        self.obs[self.pos] = obs
        self.next_obs[self.pos] = next_obs
        self.actions[self.pos] = action
        self.rewards[self.pos] = reward
        self.dones[self.pos] = float(done)
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(
        self, batch_size: int, device: torch.device | str = "cpu"
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.size < batch_size:
            raise ValueError(f"Requested batch_size={batch_size} with only {self.size} transitions.")
        idx = self._rng.sample(range(self.size), batch_size)
        return (
            torch.as_tensor(self.obs[idx], device=device),
            torch.as_tensor(self.actions[idx], device=device),
            torch.as_tensor(self.rewards[idx], device=device),
            torch.as_tensor(self.next_obs[idx], device=device),
            torch.as_tensor(self.dones[idx], device=device),
        )


@dataclass
class DQNConfig:
    in_channels: int = 4
    num_actions: int = 6
    gamma: float = 0.99
    learning_rate: float = 1e-4
    target_update_interval: int = 1000
    max_grad_norm: float = 10.0


class DQNAgent:
    """CNN-DQN agent with periodic hard target-network synchronization."""

    def __init__(self, cfg: DQNConfig, device: torch.device | str = "cpu") -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        self.online_net = AtariCNNQNetwork(cfg.in_channels, cfg.num_actions).to(self.device)
        self.target_net = AtariCNNQNetwork(cfg.in_channels, cfg.num_actions).to(self.device)
        self.sync_target()
        for param in self.target_net.parameters():
            param.requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.online_net.parameters(), lr=cfg.learning_rate)
        self.steps = 0

    def sync_target(self) -> None:
        self.target_net.load_state_dict(self.online_net.state_dict())

    def select_action(self, obs: np.ndarray, epsilon: float, rng: random.Random) -> int:
        if rng.random() < epsilon:
            return rng.randrange(self.cfg.num_actions)
        with torch.no_grad():
            obs_t = torch.as_tensor(obs, device=self.device).unsqueeze(0)
            return int(torch.argmax(self.online_net(obs_t), dim=-1).item())

    def update(self, replay: ReplayBuffer, batch_size: int) -> float:
        obs, actions, rewards, next_obs, dones = replay.sample(batch_size, device=self.device)
        q_values = self.online_net(obs).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_q = self.target_net(next_obs).max(dim=1).values
            targets = rewards + self.cfg.gamma * (1.0 - dones) * next_q
        loss = F.smooth_l1_loss(q_values, targets)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_net.parameters(), self.cfg.max_grad_norm)
        self.optimizer.step()

        self.steps += 1
        if self.steps % self.cfg.target_update_interval == 0:
            self.sync_target()
        return float(loss.item())
