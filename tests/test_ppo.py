import torch
from stable_baselines3.common.callbacks import BaseCallback

from algorithms.ppo import PPOPolicy, build_model, parameter_counts
from scheduler.environment import ClusterEnv
from scheduler.settings import load_config, load_nodes
from scheduler.task import TaskSpec


class LegalTrainingCallback(BaseCallback):
    def _on_step(self):
        for action, mask in zip(self.locals["actions"], self.locals["action_masks"], strict=True):
            assert mask[int(action)]
        return True


def test_masked_training_save_and_inference(tmp_path):
    torch.set_num_threads(1)
    env = ClusterEnv(load_nodes(), [TaskSpec("big", 0, 32, 64, 4, 4),
                                   TaskSpec("later", 3, 32, 64, 2, 2)])
    config = load_config("training")
    config.update(n_steps=16, batch_size=8, n_epochs=1)
    model = build_model(env, config, seed=42)
    assert parameter_counts(model) == {"actor": 42577, "critic": 32257, "total": 74834}
    model.learn(48, callback=LegalTrainingCallback())
    path = tmp_path / "model.zip"
    model.save(path)
    original, reloaded = PPOPolicy(model), PPOPolicy.load(path)
    reloaded.check_spaces(env)
    obs, _ = env.reset()
    while True:
        mask = env.action_masks()
        view = env.get_public_view()
        action = reloaded.select_action(obs, mask, view)
        assert action == original.select_action(obs, mask, view) and mask[action]
        obs, _, terminated, truncated, _ = env.step(action)
        assert not truncated
        if terminated:
            break
