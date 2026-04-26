import os
from typing import Dict

import numpy as np
import torch
import torch.nn as nn


class _PolicyNet(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, action_dim),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor(obs)


def _build_policy_from_checkpoint(path: str) -> _PolicyNet:
    state_dict = torch.load(path, map_location="cpu")
    obs_dim = int(state_dict["actor.0.weight"].shape[1])
    action_dim = int(state_dict["actor.4.weight"].shape[0])

    policy = _PolicyNet(obs_dim=obs_dim, action_dim=action_dim)
    policy.load_state_dict(
        {
            "actor.0.weight": state_dict["actor.0.weight"],
            "actor.0.bias": state_dict["actor.0.bias"],
            "actor.2.weight": state_dict["actor.2.weight"],
            "actor.2.bias": state_dict["actor.2.bias"],
            "actor.4.weight": state_dict["actor.4.weight"],
            "actor.4.bias": state_dict["actor.4.bias"],
        }
    )
    policy.eval()
    return policy


class solution:
    def __init__(self):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        ckpt_dir = os.path.join(base_dir, "checkpoints")

        self._policies: Dict[str, _PolicyNet] = {}
        for i in range(6):
            agent_id = f"agent_{i}"
            ckpt_path = os.path.join(ckpt_dir, f"{agent_id}.pt")
            self._policies[agent_id] = _build_policy_from_checkpoint(ckpt_path)

    def compute_action(
        self,
        agent_id: str,
        full_obs_normalized: dict,
        full_obs: dict,
        global_state: dict,
    ):
        if agent_id not in self._policies:
            return 0

        obs = np.asarray(full_obs_normalized[agent_id], dtype=np.float32).reshape(1, -1)
        obs_t = torch.from_numpy(obs)
        with torch.no_grad():
            logits = self._policies[agent_id](obs_t)
            action = int(torch.argmax(logits, dim=-1).item())
        return action


