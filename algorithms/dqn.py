"""PyTorch Q 网络、掩码推理、经验回放及 TD 更新。"""
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from scheduler.environment import ClusterEnv
from scheduler.observation import ActionMask, Observation, OnlineView

DQNVariant = Literal["dqn", "double_dqn", "dueling_double_dqn"]
DQN_VARIANTS = ("dqn", "double_dqn", "dueling_double_dqn")


class QNetwork(nn.Module):
    def __init__(
        self, observation_size: int, n_actions: int, hidden_sizes: tuple[int, ...],
        variant: DQNVariant,
    ) -> None:
        super().__init__()
        if variant not in DQN_VARIANTS:
            raise ValueError(f"Unknown DQN variant: {variant}")
        self.observation_size = observation_size
        self.n_actions = n_actions
        self.hidden_sizes = hidden_sizes
        self.variant = variant
        layers = []
        width = observation_size
        for hidden in hidden_sizes:
            layers.extend((nn.Linear(width, hidden), nn.ReLU()))
            width = hidden
        self.features = nn.Sequential(*layers)
        self.action_values = nn.Linear(width, n_actions)
        self.state_value = nn.Linear(width, 1) if variant == "dueling_double_dqn" else None

    def forward(self, observation: Tensor) -> Tensor:
        features = self.features(observation)
        scores = self.action_values(features)
        if self.state_value is None:
            return scores
        return self.state_value(features) + (scores - scores.mean(dim=-1, keepdim=True))


def masked_values(q_values: Tensor, masks: Tensor) -> Tensor:
    return q_values.masked_fill(~masks, -torch.inf)


class DQNPolicy:
    def __init__(self, network: QNetwork) -> None:
        self.network = network

    @classmethod
    def load(cls, path: Path, *, device: str = "cpu") -> "DQNPolicy":
        payload = torch.load(path, map_location=device, weights_only=True)
        model = QNetwork(**payload["architecture"]).to(device)
        model.load_state_dict(payload["state_dict"])
        return cls(model.eval())

    def save(self, path: Path) -> None:
        model = self.network
        torch.save({
            "architecture": {
                "observation_size": model.observation_size, "n_actions": model.n_actions,
                "hidden_sizes": model.hidden_sizes, "variant": model.variant,
            },
            "state_dict": model.state_dict(),
        }, path)

    def check_spaces(self, env: ClusterEnv) -> None:
        if (env.observation_space.shape != (self.network.observation_size,)
                or env.action_space.n != self.network.n_actions):
            raise ValueError("DQN checkpoint and environment have different spaces")

    @torch.no_grad()
    def greedy_action(self, observation: Observation, mask: ActionMask) -> int:
        if not mask.any():
            raise ValueError("Action mask has no legal action")
        device = self.network.action_values.weight.device
        values = self.network(torch.as_tensor(observation, device=device))
        return int(masked_values(values, torch.as_tensor(mask, device=device)).argmax().item())

    def explore(
        self, observation: Observation, mask: ActionMask, epsilon: float, rng: np.random.Generator,
    ) -> tuple[int, bool]:
        if rng.random() < epsilon:
            legal = np.flatnonzero(mask)
            if legal.size == 0:
                raise ValueError("Action mask has no legal action")
            return int(rng.choice(legal)), True
        return self.greedy_action(observation, mask), False

    def select_action(self, observation: Observation, action_mask: ActionMask, view: OnlineView) -> int:
        return self.greedy_action(observation, action_mask)


@dataclass(slots=True)
class ReplayBatch:
    observations: Tensor
    masks: Tensor
    actions: Tensor
    rewards: Tensor
    next_observations: Tensor
    next_masks: Tensor
    terminated: Tensor
    truncated: Tensor


class ReplayBuffer:
    """预先分配的循环数组。每次写入复制数据，随机无放回抽取一批。"""

    def __init__(self, capacity: int, observation_size: int, n_actions: int) -> None:
        self.capacity = capacity
        self.size = self.position = 0
        self.observations = np.empty((capacity, observation_size), dtype=np.float32)
        self.masks = np.empty((capacity, n_actions), dtype=np.bool_)
        self.actions = np.empty(capacity, dtype=np.int64)
        self.rewards = np.empty(capacity, dtype=np.float32)
        self.next_observations = np.empty_like(self.observations)
        self.next_masks = np.empty_like(self.masks)
        self.terminated = np.empty(capacity, dtype=np.bool_)
        self.truncated = np.empty_like(self.terminated)

    def add(
        self, observation: Observation, mask: ActionMask, action: int, reward: float,
        next_observation: Observation, next_mask: ActionMask, terminated: bool, truncated: bool,
    ) -> None:
        if not 0 <= action < len(mask) or not mask[action]:
            raise ValueError(f"Cannot store illegal action {action}")
        index = self.position
        self.observations[index], self.masks[index] = observation, mask
        self.actions[index], self.rewards[index] = action, reward
        self.next_observations[index], self.next_masks[index] = next_observation, next_mask
        self.terminated[index], self.truncated[index] = terminated, truncated
        self.position = (index + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, size: int, rng: np.random.Generator, device: str) -> ReplayBatch:
        indices = rng.choice(self.size, size=size, replace=False)
        return ReplayBatch(*(torch.as_tensor(array[indices], device=device) for array in (
            self.observations, self.masks, self.actions, self.rewards, self.next_observations,
            self.next_masks, self.terminated, self.truncated,
        )))


@torch.no_grad()
def td_targets(
    batch: ReplayBatch, online: QNetwork, target: QNetwork, *, gamma: float, double: bool,
) -> Tensor:
    # 训练器把截断视为安全上限失败并中止。此处屏蔽两类结束状态作为保护。
    live = ~(batch.terminated | batch.truncated)
    rewards = batch.rewards.clone()
    if not live.any():
        return rewards
    observations, masks = batch.next_observations[live], batch.next_masks[live]
    if not masks.any(dim=1).all():
        raise ValueError("A continuing transition has no legal next action")
    target_values = target(observations)
    if double:
        actions = masked_values(online(observations), masks).argmax(dim=1, keepdim=True)
        future = target_values.gather(1, actions).squeeze(1)
    else:
        future = masked_values(target_values, masks).amax(dim=1)
    rewards[live] += gamma * future
    return rewards


def optimize(
    batch: ReplayBatch, online: QNetwork, target: QNetwork, optimizer: torch.optim.Optimizer,
    *, gamma: float, max_grad_norm: float,
) -> tuple[dict[str, float], Tensor]:
    values = online(batch.observations)
    chosen = values.gather(1, batch.actions[:, None]).squeeze(1)
    expected = td_targets(batch, online, target, gamma=gamma, double=online.variant != "dqn")
    loss = F.smooth_l1_loss(chosen, expected)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = nn.utils.clip_grad_norm_(online.parameters(), max_grad_norm, error_if_nonfinite=True)
    optimizer.step()
    return {
        "td_loss": loss.item(),
        "td_abs_error": (expected - chosen.detach()).abs().mean().item(),
        "grad_norm_before_clip": norm.item(),
    }, values.detach()
