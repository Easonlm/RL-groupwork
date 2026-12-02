"""MaskablePPO 模型构造、参数统计和统一推理接口。"""
from pathlib import Path
from typing import Any

from gymnasium import Env
from sb3_contrib import MaskablePPO
from torch import nn

from scheduler.environment import ClusterEnv
from scheduler.observation import ActionMask, Observation, OnlineView


def build_model(env: Env[Observation, int], config: dict[str, Any], seed: int) -> MaskablePPO:
    names = ("learning_rate", "gamma", "gae_lambda", "n_steps", "batch_size", "n_epochs",
             "clip_range", "ent_coef", "vf_coef", "max_grad_norm", "device")
    hidden = list(config["hidden_sizes"])
    return MaskablePPO(
        "MlpPolicy", env, seed=seed, verbose=0,
        policy_kwargs={"net_arch": {"pi": hidden, "vf": hidden}, "activation_fn": nn.Tanh},
        **{name: config[name] for name in names},
    )


def parameter_counts(model: MaskablePPO) -> dict[str, int]:
    def count(*modules: nn.Module) -> int:
        return sum(p.numel() for module in modules for p in module.parameters() if p.requires_grad)

    policy = model.policy
    return {
        "actor": count(policy.mlp_extractor.policy_net, policy.action_net),
        "critic": count(policy.mlp_extractor.value_net, policy.value_net),
        "total": count(policy),
    }


class PPOPolicy:
    def __init__(self, model: MaskablePPO) -> None:
        self.model = model

    @classmethod
    def load(cls, path: Path) -> "PPOPolicy":
        return cls(MaskablePPO.load(path, device="cpu"))

    def check_spaces(self, env: ClusterEnv) -> None:
        if self.model.observation_space != env.observation_space or self.model.action_space != env.action_space:
            raise ValueError("模型与环境的观测或动作空间不同，请核对节点数、候选容量和消融设置")

    def select_action(self, observation: Observation, action_mask: ActionMask, view: OnlineView) -> int:
        action, _ = self.model.predict(observation, action_masks=action_mask, deterministic=True)
        return int(action.item())
