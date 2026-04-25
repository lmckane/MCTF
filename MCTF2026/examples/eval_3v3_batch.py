import argparse
import copy
import statistics
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from torch.distributions.categorical import Categorical

from pyquaticus.mctf26_config import config_dict_std as mctf_config
from pyquaticus.envs.competition_pyquaticus import CompPyquaticusEnv


def make_env(render_mode: str | None, sim_speedup_factor: int):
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
    cfg["sim_speedup_factor"] = int(sim_speedup_factor)
    return CompPyquaticusEnv(render_mode=render_mode, config_dict=cfg, reward_config=rewards)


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
            f"Failed loading checkpoint '{path}'. Likely action-space mismatch.\nOriginal error: {exc}"
        ) from exc


def zero_agent_metrics() -> Dict[str, float]:
    return {
        "oob_entries": 0.0,
        "oob_dwell_steps": 0.0,
        "flag_pickups": 0.0,
        "flag_drops": 0.0,
        "flag_captures": 0.0,
        "near_flag_entries": 0.0,
        "near_flag_pickups": 0.0,
        "episode_reward": 0.0,
        "near_flag_conversion": 0.0,
    }


def run_episode(env, policies, max_steps: int):
    obs, _ = env.reset()
    terms = {"agent_0": False}
    rsum = {aid: 0.0 for aid in policies}
    behavior = {aid: zero_agent_metrics() for aid in policies}
    near_prev = {aid: False for aid in policies}
    steps = 0

    while not any(terms.values()) and steps < max_steps:
        prev_state = copy.deepcopy(env.state)
        actions = {}
        for aid in obs:
            with torch.no_grad():
                action = policies[aid].get_action_and_value(torch.from_numpy(obs[aid]))[0]
            actions[aid] = action.detach().cpu().numpy()

        obs, rews, terms, truncs, _ = env.step(actions)
        steps += 1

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
                behavior[aid]["oob_entries"] += 1.0
            if cur_oob:
                behavior[aid]["oob_dwell_steps"] += 1.0
            if cur_has and not prev_has:
                behavior[aid]["flag_pickups"] += 1.0
            if prev_has and not cur_has:
                behavior[aid]["flag_drops"] += 1.0

            prev_caps = int(prev_state["captures"][team_idx])
            cur_caps = int(env.state["captures"][team_idx])
            if cur_caps > prev_caps and prev_has and not cur_has:
                behavior[aid]["flag_captures"] += 1.0

            cur_pos = np.asarray(env.state["agent_position"][idx], dtype=float)
            enemy_flag = np.asarray(env.state["flag_position"][other_team_idx], dtype=float)
            near = np.linalg.norm(cur_pos - enemy_flag) <= 1.5 * env.catch_radius
            if near and not near_prev[aid]:
                behavior[aid]["near_flag_entries"] += 1.0
            if cur_has and (not prev_has) and (near_prev[aid] or near):
                behavior[aid]["near_flag_pickups"] += 1.0
            near_prev[aid] = near

    for aid in behavior:
        behavior[aid]["episode_reward"] = rsum[aid]
        entries = behavior[aid]["near_flag_entries"]
        behavior[aid]["near_flag_conversion"] = (
            behavior[aid]["near_flag_pickups"] / entries if entries > 0 else 0.0
        )

    final_caps = env.state["captures"]
    blue_caps = int(final_caps[0])
    red_caps = int(final_caps[1])
    return {"steps": steps, "blue_caps": blue_caps, "red_caps": red_caps, "behavior": behavior}


def mean_std(values: List[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    if len(values) == 1:
        return values[0], 0.0
    return statistics.mean(values), statistics.pstdev(values)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Batch-evaluate 3v3 checkpoints over many games.")
    parser.add_argument("agent_0")
    parser.add_argument("agent_1")
    parser.add_argument("agent_2")
    parser.add_argument("agent_3")
    parser.add_argument("agent_4")
    parser.add_argument("agent_5")
    parser.add_argument("--games", type=int, default=12, help="number of evaluation games")
    parser.add_argument("--max-steps", type=int, default=600, help="max steps per game")
    parser.add_argument("--render", action="store_true", help="render environment window")
    parser.add_argument(
        "--sim-speedup-factor",
        type=int,
        default=10,
        help="pyquaticus sim_speedup_factor to evaluate at (default: 10)",
    )
    args = parser.parse_args()

    env = make_env("human" if args.render else None, args.sim_speedup_factor)
    policies = {
        aid: PPO(env.observation_space(aid), env.action_space(aid))
        for aid in ("agent_0", "agent_1", "agent_2", "agent_3", "agent_4", "agent_5")
    }
    load_checkpoint(policies["agent_0"], args.agent_0)
    load_checkpoint(policies["agent_1"], args.agent_1)
    load_checkpoint(policies["agent_2"], args.agent_2)
    load_checkpoint(policies["agent_3"], args.agent_3)
    load_checkpoint(policies["agent_4"], args.agent_4)
    load_checkpoint(policies["agent_5"], args.agent_5)

    per_agent_series: Dict[str, Dict[str, List[float]]] = {
        aid: {k: [] for k in zero_agent_metrics().keys()} for aid in policies
    }
    team_blue_caps: List[float] = []
    team_red_caps: List[float] = []
    game_wins = {"blue": 0, "red": 0, "draw": 0}

    for game_idx in range(1, args.games + 1):
        episode = run_episode(env, policies, max_steps=args.max_steps)
        blue_caps = float(episode["blue_caps"])
        red_caps = float(episode["red_caps"])
        team_blue_caps.append(blue_caps)
        team_red_caps.append(red_caps)
        if blue_caps > red_caps:
            game_wins["blue"] += 1
        elif red_caps > blue_caps:
            game_wins["red"] += 1
        else:
            game_wins["draw"] += 1

        for aid, metrics in episode["behavior"].items():
            for key, val in metrics.items():
                per_agent_series[aid][key].append(float(val))

        print(
            f"Game {game_idx:02d}/{args.games}: blue_caps={int(blue_caps)} red_caps={int(red_caps)}",
            flush=True,
        )

    print("\n=== Team Summary ===")
    print(f"sim_speedup_factor: {args.sim_speedup_factor}")
    m_blue, s_blue = mean_std(team_blue_caps)
    m_red, s_red = mean_std(team_red_caps)
    print(f"Blue caps: mean={m_blue:.3f} std={s_blue:.3f}")
    print(f"Red  caps: mean={m_red:.3f} std={s_red:.3f}")
    print(f"Wins: {game_wins}")

    print("\n=== Per-Agent Summary (mean ± std) ===")
    metric_order = [
        "oob_entries",
        "oob_dwell_steps",
        "flag_pickups",
        "flag_drops",
        "flag_captures",
        "near_flag_entries",
        "near_flag_pickups",
        "near_flag_conversion",
        "episode_reward",
    ]
    for aid in ("agent_0", "agent_1", "agent_2", "agent_3", "agent_4", "agent_5"):
        print(f"\n{aid}:")
        for key in metric_order:
            m, s = mean_std(per_agent_series[aid][key])
            print(f"  {key}: {m:.3f} ± {s:.3f}")

    env.close()
