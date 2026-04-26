import argparse
import copy
import statistics
import sys
import types
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from torch.distributions.categorical import Categorical

# Base policies import MOOS bridge modules that require pymoos.
# Inject a minimal stub so heuristic policies can run without MOOS installed.
if "pymoos" not in sys.modules:
    sys.modules["pymoos"] = types.ModuleType("pymoos")

from pyquaticus.base_policies.base_combined import Heuristic_CTF_Agent
from pyquaticus.mctf26_config import config_dict_std as mctf_config
from pyquaticus.envs.competition_pyquaticus import CompPyquaticusEnv
from pyquaticus.utils.utils import angle180, mag_bearing_to, mag_heading_to_vec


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


class PPOPolicyAdapter:
    def __init__(self, policy):
        self.policy = policy

    def act(self, obs, info):
        with torch.no_grad():
            action = self.policy.get_action_and_value(torch.from_numpy(obs))[0]
        return int(action.detach().cpu().item())


class HeuristicPolicyAdapter:
    def __init__(self, agent_id, env, mode):
        self.policy = Heuristic_CTF_Agent(agent_id, env, mode=mode)

    def act(self, obs, info):
        return int(self.policy.compute_action(obs, info))


def build_policy_for_agent(agent_id, env, kind, ckpt_path, heuristic_mode):
    if kind == "heuristic":
        return HeuristicPolicyAdapter(agent_id, env, mode=heuristic_mode)
    if not ckpt_path:
        raise ValueError(f"{agent_id} is PPO but no checkpoint was provided")
    ppo = PPO(env.observation_space(agent_id), env.action_space(agent_id))
    load_checkpoint(ppo, ckpt_path)
    return PPOPolicyAdapter(ppo)


def _best_discrete_action_toward_heading(discrete_action_map, rel_heading_target, full_speed_only=True):
    best_idx = None
    best_err = None
    for idx, (spd, rel_hdg) in enumerate(discrete_action_map):
        if spd <= 0:
            continue
        if full_speed_only and spd < 3:
            continue
        err = abs(angle180(float(rel_hdg) - float(rel_heading_target)))
        if best_err is None or err < best_err:
            best_err = err
            best_idx = idx
    if best_idx is None:
        return 23
    return int(best_idx)


def apply_boundary_action_shield(env, aid, action_idx, shield_cfg, shield_teams=None):
    if shield_cfg is None or (not shield_cfg.get("enabled", False)):
        return int(action_idx)
    if action_idx < 0 or action_idx >= len(env.discrete_action_map):
        return int(action_idx)
    if shield_teams is not None:
        team_idx = int(env.players[aid].team)
        if team_idx not in shield_teams:
            return int(action_idx)

    margin = float(shield_cfg.get("margin", 12.0))
    full_speed_only = bool(shield_cfg.get("full_speed_only", True))
    inward_dot_threshold = float(shield_cfg.get("inward_dot_threshold", 0.05))

    idx = env.agents.index(aid)
    player = env.players[aid]
    pos = np.asarray(env.state["agent_position"][idx], dtype=np.float32)
    env_ll = np.asarray(env.env_ll, dtype=np.float32)
    env_ur = np.asarray(env.env_ur, dtype=np.float32)
    dist_to_edges = np.array(
        [pos[0] - env_ll[0], env_ur[0] - pos[0], pos[1] - env_ll[1], env_ur[1] - pos[1]],
        dtype=np.float32,
    )
    if np.min(dist_to_edges) > margin:
        return int(action_idx)

    desired_speed, rel_hdg = env.discrete_action_map[int(action_idx)]
    if desired_speed <= 0:
        return int(action_idx)

    cmd_heading = float(player.heading) + float(rel_hdg)
    cmd_vec = mag_heading_to_vec(1.0, cmd_heading)
    center = 0.5 * (env_ll + env_ur)
    to_center = center - pos
    center_norm = np.linalg.norm(to_center)
    if center_norm <= 1e-6:
        return int(action_idx)
    if float(np.dot(cmd_vec, to_center / center_norm)) >= inward_dot_threshold:
        return int(action_idx)

    _, rel_to_center = mag_bearing_to(pos, center, float(player.heading))
    return _best_discrete_action_toward_heading(
        env.discrete_action_map, rel_to_center, full_speed_only=full_speed_only
    )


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


def run_episode(env, policies, max_steps: int, action_shield_cfg=None, shield_teams=None):
    obs, info = env.reset()
    terms = {"agent_0": False}
    truncs = {"agent_0": False}
    rsum = {aid: 0.0 for aid in policies}
    behavior = {aid: zero_agent_metrics() for aid in policies}
    near_prev = {aid: False for aid in policies}
    steps = 0

    while not any(terms.values()) and not any(truncs.values()) and steps < max_steps:
        prev_state = copy.deepcopy(env.state)
        actions = {}
        for aid in obs:
            proposed = policies[aid].act(obs[aid], info)
            actions[aid] = apply_boundary_action_shield(
                env, aid, int(proposed), action_shield_cfg, shield_teams=shield_teams
            )

        obs, rews, terms, truncs, info = env.step(actions)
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
    parser.add_argument("agent_0", nargs="?")
    parser.add_argument("agent_1", nargs="?")
    parser.add_argument("agent_2", nargs="?")
    parser.add_argument("agent_3", nargs="?")
    parser.add_argument("agent_4", nargs="?")
    parser.add_argument("agent_5", nargs="?")
    parser.add_argument("--agent-0-ckpt")
    parser.add_argument("--agent-1-ckpt")
    parser.add_argument("--agent-2-ckpt")
    parser.add_argument("--agent-3-ckpt")
    parser.add_argument("--agent-4-ckpt")
    parser.add_argument("--agent-5-ckpt")
    parser.add_argument("--agent-0-kind", choices=["ppo", "heuristic"], default="ppo")
    parser.add_argument("--agent-1-kind", choices=["ppo", "heuristic"], default="ppo")
    parser.add_argument("--agent-2-kind", choices=["ppo", "heuristic"], default="ppo")
    parser.add_argument("--agent-3-kind", choices=["ppo", "heuristic"], default="ppo")
    parser.add_argument("--agent-4-kind", choices=["ppo", "heuristic"], default="ppo")
    parser.add_argument("--agent-5-kind", choices=["ppo", "heuristic"], default="ppo")
    parser.add_argument("--heuristic-mode", choices=["easy", "medium", "hard"], default="hard")
    parser.add_argument("--action-shield", action="store_true")
    parser.add_argument("--action-shield-margin", type=float, default=12.0)
    parser.add_argument("--action-shield-inward-dot-threshold", type=float, default=0.05)
    parser.add_argument("--action-shield-full-speed-only", action="store_true")
    parser.add_argument(
        "--action-shield-team",
        choices=["all", "blue", "red"],
        default="all",
        help="which team gets boundary action shield when enabled",
    )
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
    shield_cfg = {
        "enabled": bool(args.action_shield),
        "margin": float(args.action_shield_margin),
        "inward_dot_threshold": float(args.action_shield_inward_dot_threshold),
        "full_speed_only": bool(args.action_shield_full_speed_only),
    }
    shield_teams = None
    if args.action_shield:
        if args.action_shield_team == "blue":
            shield_teams = {0}
        elif args.action_shield_team == "red":
            shield_teams = {1}

    ckpt_0 = args.agent_0_ckpt if args.agent_0_ckpt else args.agent_0
    ckpt_1 = args.agent_1_ckpt if args.agent_1_ckpt else args.agent_1
    ckpt_2 = args.agent_2_ckpt if args.agent_2_ckpt else args.agent_2
    ckpt_3 = args.agent_3_ckpt if args.agent_3_ckpt else args.agent_3
    ckpt_4 = args.agent_4_ckpt if args.agent_4_ckpt else args.agent_4
    ckpt_5 = args.agent_5_ckpt if args.agent_5_ckpt else args.agent_5

    env = make_env("human" if args.render else None, args.sim_speedup_factor)
    policies = {
        "agent_0": build_policy_for_agent(
            "agent_0", env, args.agent_0_kind, ckpt_0, args.heuristic_mode
        ),
        "agent_1": build_policy_for_agent(
            "agent_1", env, args.agent_1_kind, ckpt_1, args.heuristic_mode
        ),
        "agent_2": build_policy_for_agent(
            "agent_2", env, args.agent_2_kind, ckpt_2, args.heuristic_mode
        ),
        "agent_3": build_policy_for_agent(
            "agent_3", env, args.agent_3_kind, ckpt_3, args.heuristic_mode
        ),
        "agent_4": build_policy_for_agent(
            "agent_4", env, args.agent_4_kind, ckpt_4, args.heuristic_mode
        ),
        "agent_5": build_policy_for_agent(
            "agent_5", env, args.agent_5_kind, ckpt_5, args.heuristic_mode
        ),
    }

    per_agent_series: Dict[str, Dict[str, List[float]]] = {
        aid: {k: [] for k in zero_agent_metrics().keys()} for aid in policies
    }
    team_blue_caps: List[float] = []
    team_red_caps: List[float] = []
    game_wins = {"blue": 0, "red": 0, "draw": 0}

    for game_idx in range(1, args.games + 1):
        episode = run_episode(
            env,
            policies,
            max_steps=args.max_steps,
            action_shield_cfg=shield_cfg if args.action_shield else None,
            shield_teams=shield_teams,
        )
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
