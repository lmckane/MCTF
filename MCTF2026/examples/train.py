# Core Imports
import sys
import os
import time 
import copy
import warnings
from dataclasses import dataclass, field
from typing import Optional

import tyro
from torch.utils.tensorboard import SummaryWriter
import gymnasium as gym
import numpy as np 
import torch 
import random 

#Buffer/ML algorithms
from simplemarl.vecenv import SerialVecEnv, ParallelVecEnv, SubProcVecEnv
from simplemarl.algorithms import ppo
from simplemarl.buffer import Buffer
from simplemarl.parallel_pet_wrapper import GymnasiumToPettingZooParallel

#Pyquaticus Environment Imports
from pyquaticus import pyquaticus_v0
from pyquaticus.mctf26_config import config_dict_std as mctf_config
from pyquaticus.envs.competition_pyquaticus import CompPyquaticusEnv
from pyquaticus.utils.utils import angle180, mag_bearing_to, mag_heading_to_vec


TRAIN_REWARD_FN_NAME = "mctf_individual_shaping"
TRAIN_OOB_SPEED_FRAC = 0.5
TRAIN_TAG_ON_OOB = True


def _comp_pyquaticus_env_thunk():
    """Module-level factory for SubProcVecEnv pickling on Windows (spawn)."""
    import pyquaticus.utils.rewards as rew

    reward_fn = getattr(rew, TRAIN_REWARD_FN_NAME)
    rews = {
        "agent_0": reward_fn,
        "agent_1": reward_fn,
        "agent_2": reward_fn,
        "agent_3": reward_fn,
        "agent_4": reward_fn,
        "agent_5": reward_fn,
    }
    cfg = copy.deepcopy(mctf_config)
    cfg["oob_speed_frac"] = TRAIN_OOB_SPEED_FRAC
    cfg["tag_on_oob"] = TRAIN_TAG_ON_OOB
    return CompPyquaticusEnv(render_mode=None, config_dict=cfg, reward_config=rews)


def make_env():
    return _comp_pyquaticus_env_thunk


def _get_next_archive_dir(example_dir):
    existing = []
    for name in os.listdir(example_dir):
        if not name.startswith("models_v"):
            continue
        suffix = name.replace("models_v", "", 1)
        if suffix.isdigit():
            existing.append(int(suffix))
    next_idx = (max(existing) + 1) if existing else 0
    return os.path.join(example_dir, f"models_v{next_idx}")


def archive_existing_artifacts(example_dir, save_path):
    models_dir = os.path.join(example_dir, save_path)
    runs_dir = os.path.join(example_dir, "runs")
    has_models = os.path.isdir(models_dir)
    has_runs = os.path.isdir(runs_dir)

    if not has_models and not has_runs:
        return None

    archive_dir = _get_next_archive_dir(example_dir)
    if has_models:
        moved = False
        last_err = None
        for _ in range(5):
            try:
                os.replace(models_dir, archive_dir)
                moved = True
                break
            except PermissionError as err:
                last_err = err
                time.sleep(0.75)
        if not moved:
            warnings.warn(
                f"Could not archive models directory due to file lock: {last_err}. Continuing run startup.",
                RuntimeWarning,
            )
            os.makedirs(archive_dir, exist_ok=True)
    else:
        os.makedirs(archive_dir, exist_ok=False)

    if has_runs:
        target_runs = os.path.join(archive_dir, "runs")
        if os.path.exists(target_runs):
            raise RuntimeError(f"Archive destination already contains runs: {target_runs}")
        try:
            os.replace(runs_dir, target_runs)
        except PermissionError as err:
            warnings.warn(
                f"Could not archive runs directory due to file lock: {err}. Continuing run startup.",
                RuntimeWarning,
            )

    return archive_dir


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


def _apply_boundary_action_shield(env, aid, action_idx, shield_cfg):
    if shield_cfg is None or (not shield_cfg.get("enabled", False)):
        return int(action_idx)
    if action_idx < 0 or action_idx >= len(env.discrete_action_map):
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



def run_game(env_fn, policies, num_games, max_steps, action_shield_cfg=None):
    env = env_fn()()
    rews = {aid:0.0 for aid in policies}
    for i in range(num_games):
        terms = {'agent_0':False}
        obs,_ = env.reset()
        for _ in range(max_steps):
            if any(terms.values()):
                break
            actions = {}
            for aid in obs:
                with torch.no_grad():
                    acts,_,_,_ = policies[aid].get_action_and_value(torch.from_numpy(obs[aid]))
                proposed = int(acts.detach().cpu().item())
                actions[aid] = _apply_boundary_action_shield(
                    env, aid, proposed, action_shield_cfg
                )
            obs, r, terms, truncs,_ = env.step(actions)
            for aid in r:
                rews[aid] += r[aid]
    for aid in rews:
        rews[aid] /= num_games
    env.close()
    return rews


def evaluate_behavior(env_fn, policies, num_games, max_steps, action_shield_cfg=None):
    env = env_fn()()
    aids = list(policies.keys())
    metrics = {
        aid: {
            "oob_entries": 0.0,
            "oob_dwell_steps": 0.0,
            "flag_pickups": 0.0,
            "flag_drops": 0.0,
            "flag_captures": 0.0,
            "near_flag_entries": 0.0,
            "near_flag_pickups": 0.0,
            "episode_reward": 0.0,
        }
        for aid in aids
    }

    for _ in range(num_games):
        obs, _ = env.reset()
        terms = {"agent_0": False}
        near_flag_prev = {aid: False for aid in aids}

        for _ in range(max_steps):
            if any(terms.values()):
                break

            prev_state = copy.deepcopy(env.state)
            actions = {}
            for aid in obs:
                with torch.no_grad():
                    acts, _, _, _ = policies[aid].get_action_and_value(torch.from_numpy(obs[aid]))
                proposed = int(acts.detach().cpu().item())
                actions[aid] = _apply_boundary_action_shield(
                    env, aid, proposed, action_shield_cfg
                )

            obs, rews, terms, truncs, _ = env.step(actions)
            cur_state = env.state

            for aid in aids:
                idx = env.agents.index(aid)
                team_idx = int(env.players[aid].team)
                other_team_idx = int(not team_idx)

                prev_oob = bool(prev_state["agent_oob"][idx])
                cur_oob = bool(cur_state["agent_oob"][idx])
                prev_has_flag = bool(prev_state["agent_has_flag"][idx])
                cur_has_flag = bool(cur_state["agent_has_flag"][idx])

                if cur_oob and not prev_oob:
                    metrics[aid]["oob_entries"] += 1.0
                if cur_oob:
                    metrics[aid]["oob_dwell_steps"] += 1.0
                if cur_has_flag and not prev_has_flag:
                    metrics[aid]["flag_pickups"] += 1.0
                if prev_has_flag and not cur_has_flag:
                    metrics[aid]["flag_drops"] += 1.0

                team_caps_prev = int(prev_state["captures"][team_idx])
                team_caps_cur = int(cur_state["captures"][team_idx])
                if team_caps_cur > team_caps_prev and prev_has_flag and not cur_has_flag:
                    metrics[aid]["flag_captures"] += 1.0

                cur_pos = np.asarray(cur_state["agent_position"][idx], dtype=float)
                enemy_flag_pos = np.asarray(cur_state["flag_position"][other_team_idx], dtype=float)
                dist_to_enemy_flag = np.linalg.norm(cur_pos - enemy_flag_pos)
                near_flag = dist_to_enemy_flag <= 1.5 * env.catch_radius
                if near_flag and not near_flag_prev[aid]:
                    metrics[aid]["near_flag_entries"] += 1.0
                if cur_has_flag and (not prev_has_flag) and (near_flag_prev[aid] or near_flag):
                    metrics[aid]["near_flag_pickups"] += 1.0
                near_flag_prev[aid] = near_flag

                metrics[aid]["episode_reward"] += float(rews[aid])

    for aid in metrics:
        for key in metrics[aid]:
            metrics[aid][key] /= max(1, num_games)
        near_entries = metrics[aid]["near_flag_entries"]
        metrics[aid]["near_flag_conversion"] = (
            metrics[aid]["near_flag_pickups"] / near_entries if near_entries > 0 else 0.0
        )

    env.close()
    return metrics



@dataclass
class Args:
    exp_name:str = os.path.basename(__file__)[:-len(".py")]
    save_path:str = "models"
    seed: int = 1
    """seed of the experiment"""
    torch_deterministic: bool = True
    """if toggled, `torch.backends.cudnn.deterministic=False`"""
    cuda: bool = True
    """if toggled, cuda will be enabled by default"""
    track: bool = False
    """if toggled, this experiment will be tracked with Weights and Biases"""    
    env_id: str = "Pyquaticus"
    """the id of the environment"""
    total_timesteps: int = 15000000
    """total timesteps of the experiments"""
    num_envs: int = 1
    """the number of parallel game environments"""
    num_workers: int = 10
    """Number of workers running num_envs environments"""
    num_steps: int = 600
    """the number of steps to run in each environment per policy rollout"""
    minibatch_size: int = 120
    """the number of mini-batches"""
    update_epochs: int = 8
    """the K epochs to update the policy"""
    # to be filled in runtime
    batch_size: int = 0
    """the batch size (computed in runtime)"""
    num_minibatches: int = 0
    """the mini-batch size (computed in runtime)"""
    num_iterations: int = 0
    """the number of iterations (computed in runtime)"""
    to_train: list = field(default_factory=lambda: ['agent_0', 'agent_1', 
                                                    'agent_2', 'agent_3', 
                                                    'agent_4', 'agent_5'])
    """the ID's of agents to which will be trained"""
    policies:dict = field(default_factory=lambda:{'agent_0':"init_ppo", 
                                                  'agent_1':"init_ppo", 
                                                  'agent_2':"init_ppo",
                                                  'agent_3':"init_ppo", 
                                                  'agent_4':'init_ppo', 
                                                  'agent_5':'init_ppo'}) #Must contain policy for every agent in pettingzooenv
    device:str="cpu"
    reward_fn: str = "mctf_individual_shaping"
    """reward function in pyquaticus.utils.rewards"""
    archive_existing_artifacts: bool = True
    """if true, archive models/runs before starting a new cycle"""
    eval_interval: int = 10
    """evaluate behavior every N training iterations (0 disables)"""
    eval_games: int = 2
    """number of episodes per periodic behavior evaluation"""
    oob_speed_frac: float = 0.5
    """fraction of normal speed while OOB (lower => stronger recovery pressure)"""
    tag_on_oob: bool = True
    """if true, agents are tagged when they go OOB"""
    action_shield: bool = True
    """if true, apply boundary action shield before stepping envs"""
    action_shield_margin: float = 12.0
    """distance (meters) from boundary where shield can intervene"""
    action_shield_inward_dot_threshold: float = 0.05
    """minimum inward alignment (dot-product) to allow an action near boundary"""
    action_shield_full_speed_only: bool = True
    """if true, shield chooses full-speed corrective actions only"""
    resume_step: Optional[int] = None
    """if set, load weights from save_path/agent_*/step_{resume_step} before training.
    total_timesteps is the full cumulative budget (including steps already represented by
    resume_step); LR annealing and the training loop continue from the matching iteration.
    Use --no-archive-existing-artifacts when resuming into the same save_path."""
if __name__ == "__main__":
    args = tyro.cli(Args)
    TRAIN_REWARD_FN_NAME = args.reward_fn
    TRAIN_OOB_SPEED_FRAC = args.oob_speed_frac
    TRAIN_TAG_ON_OOB = args.tag_on_oob
    args.batch_size = int(args.num_workers*args.num_envs * args.num_steps)
    args.num_minibatches = int(args.batch_size // args.minibatch_size)
    args.num_iterations = args.total_timesteps // args.batch_size
    resume_start_iteration = 0
    if args.resume_step is not None:
        if args.resume_step <= 0:
            raise ValueError("resume_step must be positive")
        if args.resume_step % args.batch_size != 0:
            raise ValueError(
                f"resume_step ({args.resume_step}) must be divisible by batch_size ({args.batch_size})"
            )
        if args.resume_step >= args.total_timesteps:
            raise ValueError("resume_step must be less than total_timesteps")
        resume_start_iteration = args.resume_step // args.batch_size
        if resume_start_iteration >= args.num_iterations:
            raise ValueError("resume_step implies no remaining iterations for this total_timesteps")
    avg = {}
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    global_step = int(args.resume_step) if args.resume_step is not None else 0
    env = make_env()()
    obs_spaces = env.observation_spaces
    act_spaces = env.action_spaces
    buffers = {}
    policies = {}
    logs = {}
    sw = {}
    _example_dir = os.path.dirname(os.path.abspath(__file__))
    _models_root = os.path.join(_example_dir, args.save_path)
    _runs_root = os.path.join(_example_dir, "runs")

    if args.archive_existing_artifacts:
        archived_to = archive_existing_artifacts(_example_dir, args.save_path)
        if archived_to:
            print(f"Archived previous training artifacts to: {archived_to}", flush=True)

    # Initialize Model Paths if they don't already exist
    if not os.path.exists(_models_root):
        os.makedirs(_models_root)
    
    for aid in args.to_train:
        agent_model_dir = os.path.join(_models_root, aid)
        if not os.path.exists(agent_model_dir):
            os.makedirs(agent_model_dir)
    #TODO rework so agents not training don't require a full sized buffer
    for aid in args.policies:
        if args.policies[aid] == "init_ppo":
            config = ppo.PPOConfig()
            config.ent_coef = 0.1
            config.learning_rate = 2.5e-4
            config.num_iterations = args.num_iterations 
            config.device = args.device
            policies[aid] = ppo.PPO(obs_spaces[aid], act_spaces[aid], config)
        else:
            policies[aid] = policies[args.policies[aid]] # Use agents 3-5
        if aid in args.to_train:
            buffers[aid] = Buffer(obs_spaces[aid], act_spaces[aid], args.num_envs*args.num_workers, args.num_steps)
            sw[aid] = SummaryWriter(os.path.join(_runs_root, aid))
            sw[aid].add_text(
                "hyperparameters",
                "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
            global_step=0, 
            )
        avg[aid] = 0.0
        #TODO add loading PPO and DQN algorithms

    if args.resume_step is not None:
        for aid in args.to_train:
            ckpt = os.path.join(_models_root, aid, f"step_{args.resume_step}")
            if not os.path.isfile(ckpt):
                raise FileNotFoundError(f"Missing resume checkpoint for {aid}: {ckpt}")
            state = torch.load(ckpt, map_location=args.device)
            policies[aid].load_state_dict(state, strict=True)
        print(f"Resumed all policies from step_{args.resume_step} (iteration {resume_start_iteration}/{args.num_iterations})", flush=True)

    shield_cfg = {
        "enabled": bool(args.action_shield),
        "margin": float(args.action_shield_margin),
        "inward_dot_threshold": float(args.action_shield_inward_dot_threshold),
        "full_speed_only": bool(args.action_shield_full_speed_only),
    }
    if args.action_shield:
        print(f"Boundary action shield enabled: {shield_cfg}", flush=True)
    envs = SubProcVecEnv(
        make_env(),
        args.num_workers,
        args.num_envs,
        action_shield_cfg=shield_cfg if args.action_shield else None,
    )

    iter_range = range(1, args.num_iterations + 1)
    if args.resume_step is not None:
        iter_range = range(resume_start_iteration + 1, args.num_iterations + 1)
    for iteration in iter_range:
        start_time = time.time()
        for aid in args.to_train:
            policies[aid].anneal_lr(iteration)
        #Anneal Learning Rate
        rets = envs.reset()
        
        for i in range(args.num_steps):
            #Add Observation
            for aid in args.to_train:
                buffers[aid].observations[buffers[aid].get_step()].copy_(torch.from_numpy(rets[aid]["obs"]))
                buffers[aid].dones[buffers[aid].get_step()].copy_(torch.from_numpy(np.logical_or(rets[aid]["terms"], rets[aid]["truncs"]).astype(np.float32)))
                
            #Compute actions
            actions = {}
            for aid in policies:
                with torch.no_grad():
                    act, logprob, _, value = policies[aid].get_action_and_value(buffers[aid].observations[buffers[aid].get_step()])
                    if aid in buffers:
                        buffers[aid].actions[buffers[aid].get_step()].copy_(act.squeeze(-1)) #{'actions':act.squeeze(-1), 'logprobs':logprob.squeeze(-1), 'values':value.squeeze(-1)})
                        buffers[aid].logprobs[buffers[aid].get_step()].copy_(logprob.squeeze(-1))
                        buffers[aid].values[buffers[aid].get_step()].copy_(value.squeeze(-1))
                actions[aid] = act.detach().cpu().numpy()
            envs.step_async(actions)
            rets = envs.step_wait() #obs, rew, term, trunc, info
            
            for aid in buffers:
                buffers[aid].rewards[buffers[aid].get_step()].copy_(torch.from_numpy(rets[aid]['rews']))
                buffers[aid].step()
        #Bootstrap values in all buffers GAE
        for aid in buffers:
            buffers[aid].next_value = policies[aid].get_value(torch.from_numpy(rets[aid]['obs'])).squeeze(-1)
            buffers[aid].next_done = torch.from_numpy(np.logical_or(rets[aid]["terms"], rets[aid]["truncs"]).astype(np.float32))
            buffers[aid].calculate_returns_and_advantages(policies[aid].config.gamma, policies[aid].config.gae_lambda)

        #Update policy
        policy_update_start = time.time()
        flat_batches = {}
        for aid in buffers:
            flat_batches[aid] = buffers[aid].get_flat_batch()
            
        b_inds = np.arange(args.batch_size)
        for epoch in range(args.update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, args.batch_size, args.minibatch_size):
                end = start + args.minibatch_size 
                mb_inds = b_inds[start:end]
                for aid in buffers:
                    minibatch = {k: v[mb_inds] for k, v in flat_batches[aid].items()}
                    logs[aid] = policies[aid].update(minibatch)
        for aid in buffers:
            avg[aid] = buffers[aid].get_average_return()
            buffers[aid].reset()
        
        policy_update_elapsed = time.time() - policy_update_start
        global_step += args.num_envs * args.num_workers * args.num_steps
        print(f"Iteration {iteration}/{args.num_iterations} | Iteration Elapsed {(time.time()-start_time)} | Average: {avg} | SPS {((args.num_envs*args.num_workers*args.num_steps)/(time.time()-start_time))} | Policy Update {policy_update_elapsed}",flush=True)
        for a in args.to_train:
            if iteration % 10 == 0:
                torch.save(policies[a].state_dict(), os.path.join(_models_root, a, f"step_{global_step}"))
            sw[a].add_scalar("charts/episodic_return", avg[a], global_step)

            y_pred, y_true = buffers[a].get_values().detach().cpu().numpy(), buffers[a].get_returns().detach().cpu().numpy()
            var_y = np.var(y_true)
            explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y
            
            sw[a].add_scalar("charts/learning_rate", policies[a].optimizer.param_groups[0]["lr"], global_step)
            sw[a].add_scalar("losses/value_loss", logs[a]["v_loss"], global_step)
            sw[a].add_scalar("losses/policy_loss", logs[a]["pg_loss"], global_step)
            sw[a].add_scalar("losses/entropy", logs[a]["entropy_loss"], global_step)
            sw[a].add_scalar("losses/old_approx_kl", logs[a]["old_approx_kl"], global_step)
            sw[a].add_scalar("losses/approx_kl", logs[a]["approx_kl"], global_step)
            sw[a].add_scalar("losses/clipfrac", logs[a]["clipfracs"], global_step)
            sw[a].add_scalar("losses/explained_variance", explained_var, global_step)
            sw[a].add_scalar("charts/SPS", int(((args.num_envs*args.num_workers*args.num_steps)/(time.time()-start_time))), global_step)
        if args.eval_interval > 0 and iteration % args.eval_interval == 0:
            eval_metrics = evaluate_behavior(
                make_env,
                policies,
                args.eval_games,
                args.num_steps,
                action_shield_cfg=shield_cfg if args.action_shield else None,
            )
            for aid in args.to_train:
                sw[aid].add_scalar("behavior/oob_entries", eval_metrics[aid]["oob_entries"], global_step)
                sw[aid].add_scalar("behavior/oob_dwell_steps", eval_metrics[aid]["oob_dwell_steps"], global_step)
                sw[aid].add_scalar("behavior/flag_pickups", eval_metrics[aid]["flag_pickups"], global_step)
                sw[aid].add_scalar("behavior/flag_drops", eval_metrics[aid]["flag_drops"], global_step)
                sw[aid].add_scalar("behavior/flag_captures", eval_metrics[aid]["flag_captures"], global_step)
                sw[aid].add_scalar("behavior/near_flag_entries", eval_metrics[aid]["near_flag_entries"], global_step)
                sw[aid].add_scalar("behavior/near_flag_conversion", eval_metrics[aid]["near_flag_conversion"], global_step)
                sw[aid].add_scalar("behavior/eval_reward", eval_metrics[aid]["episode_reward"], global_step)
            print(f"Behavior eval @ step {global_step}: {eval_metrics}", flush=True)
    envs.close()

    #Save Final Models
    for a in args.to_train:
        torch.save(policies[a].state_dict(), os.path.join(_models_root, a, f"step_{global_step}"))
        
