import argparse
import copy
import numpy as np
import torch
import torch.nn as nn
from torch.distributions.categorical import Categorical

from pyquaticus.mctf26_config import config_dict_std as mctf_config
from pyquaticus.envs.competition_pyquaticus import CompPyquaticusEnv


def make_env():
    import pyquaticus.utils.rewards as rew

    rewards = {
        "agent_0": rew.caps_and_grabs,
        "agent_1": rew.caps_and_grabs,
        "agent_2": rew.caps_and_grabs,
        "agent_3": rew.caps_and_grabs,
        "agent_4": rew.caps_and_grabs,
        "agent_5": rew.caps_and_grabs,
    }
    cfg = copy.deepcopy(mctf_config)
    cfg["render_saving"] = True
    return CompPyquaticusEnv(render_mode="human", config_dict=cfg, reward_config=rewards)


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class PPO(nn.Module):
    def __init__(self, obs_space, act_space):
        super().__init__()
        self.critic = nn.Sequential(
            layer_init(nn.Linear(np.array(obs_space.shape).prod(), 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 1), std=1.0),
        )
        self.actor = nn.Sequential(
            layer_init(nn.Linear(np.array(obs_space.shape).prod(), 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, act_space.n), std=0.01),
        )

    def get_action_and_value(self, x, action=None):
        logits = self.actor(x)
        probs = Categorical(logits=logits)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action), probs.entropy(), self.critic(x)


def load_checkpoint(policy, path):
    state_dict = torch.load(path, map_location="cpu")
    try:
        policy.load_state_dict(state_dict)
    except RuntimeError as exc:
        raise RuntimeError(
            f"Failed loading checkpoint '{path}'. This usually means action-space mismatch "
            f"(checkpoint trained with different ACTION_MAP size).\nOriginal error: {exc}"
        ) from exc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Deploy three mirrored trained policies in PyQuaticus.")
    parser.add_argument("agent_0", help="Path to checkpoint for policy controlling agent_0 and agent_3")
    parser.add_argument("agent_1", help="Path to checkpoint for policy controlling agent_1 and agent_4")
    parser.add_argument("agent_2", help="Path to checkpoint for policy controlling agent_2 and agent_5")
    args = parser.parse_args()

    env = make_env()
    policies = {
        "agent_0": PPO(env.observation_space("agent_0"), env.action_space("agent_0")),
        "agent_1": PPO(env.observation_space("agent_1"), env.action_space("agent_1")),
        "agent_2": PPO(env.observation_space("agent_2"), env.action_space("agent_2")),
    }
    load_checkpoint(policies["agent_0"], args.agent_0)
    load_checkpoint(policies["agent_1"], args.agent_1)
    load_checkpoint(policies["agent_2"], args.agent_2)

    policy_map = {
        "agent_0": "agent_0",
        "agent_3": "agent_0",
        "agent_1": "agent_1",
        "agent_4": "agent_1",
        "agent_2": "agent_2",
        "agent_5": "agent_2",
    }

    obs, _ = env.reset()
    terms = {"agent_0": False}
    rsum = {aid: 0.0 for aid in policy_map}
    behavior = {
        aid: {
            "oob_entries": 0,
            "oob_dwell_steps": 0,
            "flag_pickups": 0,
            "flag_drops": 0,
            "flag_captures": 0,
            "near_flag_entries": 0,
            "near_flag_pickups": 0,
        }
        for aid in policy_map
    }
    near_prev = {aid: False for aid in policy_map}
    steps = 0

    while not any(terms.values()):
        prev_state = copy.deepcopy(env.state)
        actions = {}
        for aid in obs:
            policy_key = policy_map[aid]
            with torch.no_grad():
                action = policies[policy_key].get_action_and_value(torch.from_numpy(obs[aid]))[0]
            actions[aid] = action.detach().cpu().numpy()

        obs, rews, terms, truncs, _ = env.step(actions)
        print(f"Rewards: {rews}")

        for aid in rsum:
            rsum[aid] += float(rews[aid])
            idx = env.agents.index(aid)
            team_idx = int(env.players[aid].team)
            other_team_idx = int(not team_idx)
            prev_oob = bool(prev_state["agent_oob"][idx])
            cur_oob = bool(env.state["agent_oob"][idx])
            prev_has = bool(prev_state["agent_has_flag"][idx])
            cur_has = bool(env.state["agent_has_flag"][idx])

            if cur_oob and not prev_oob:
                behavior[aid]["oob_entries"] += 1
            if cur_oob:
                behavior[aid]["oob_dwell_steps"] += 1
            if cur_has and not prev_has:
                behavior[aid]["flag_pickups"] += 1
            if prev_has and not cur_has:
                behavior[aid]["flag_drops"] += 1

            prev_caps = int(prev_state["captures"][team_idx])
            cur_caps = int(env.state["captures"][team_idx])
            if cur_caps > prev_caps and prev_has and not cur_has:
                behavior[aid]["flag_captures"] += 1

            cur_pos = np.asarray(env.state["agent_position"][idx], dtype=float)
            enemy_flag = np.asarray(env.state["flag_position"][other_team_idx], dtype=float)
            near = np.linalg.norm(cur_pos - enemy_flag) <= 1.5 * env.catch_radius
            if near and not near_prev[aid]:
                behavior[aid]["near_flag_entries"] += 1
            if cur_has and (not prev_has) and (near_prev[aid] or near):
                behavior[aid]["near_flag_pickups"] += 1
            near_prev[aid] = near

        steps += 1

    print(f"Final sum: {rsum} Steps: {steps}")
    for aid in behavior:
        entries = behavior[aid]["near_flag_entries"]
        behavior[aid]["near_flag_conversion"] = (
            behavior[aid]["near_flag_pickups"] / entries if entries > 0 else 0.0
        )
    print(f"Behavior metrics: {behavior}")
    env.buffer_to_video(recording_compression=True)
