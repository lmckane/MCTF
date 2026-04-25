# MAPPO Prep Spec (MCTF2026)

This document defines the minimum migration path from independent PPO to MAPPO-style training with a centralized critic and decentralized actors.

## Scope

- Keep actor inputs unchanged (local per-agent observations).
- Add centralized critic input (global state from env info).
- Preserve existing `SubProcVecEnv` path and Windows spawn compatibility.
- Defer policy-sharing redesign until centralized critic is stable.

## Current Constraints

- `CompPyquaticusEnv` already returns `info[agent_id]["global_state"]`.
- Current `SubProcVecEnv` training path drops `info`.
- `Buffer` stores only local-observation rollout tensors.
- `PPO` currently shares architecture assumptions for actor and critic inputs.

## Target Architecture

1. **Actor**: per-agent policy head on local obs (`obs`).
2. **Central Critic**: value head on shared global state (`global_state`).
3. **Rollout Storage**:
   - local actor obs/actions/logprobs
   - global state (central critic input)
   - central values / returns / advantages
4. **Optimization**:
   - PPO policy loss from local actor trajectory data
   - value loss from centralized critic predictions and central returns

## Implementation Steps

### Step 1 - VecEnv Info Plumbing

Files:
- `simplemarl/vecenv.py`

Changes:
- Extend shared memory specs to include `global_state`.
- In worker loop, copy `info[agent]["global_state"]` into shared memory per env slot.
- Return `global_state` in `step_wait()` and `reset()` payloads.

Acceptance:
- `examples/train.py` can access per-step central state without extra IPC copies.

### Step 2 - Buffer Schema Extension

Files:
- `simplemarl/buffer.py`

Changes:
- Add tensors:
  - `global_states`
  - `central_values`
  - `next_central_value`
- Add flat-batch export keys for central critic update path.
- Keep backward compatibility with local value fields during transition.

Acceptance:
- Buffer can produce minibatches containing both actor and critic inputs.

### Step 3 - PPO Split (Actor vs Central Critic)

Files:
- `simplemarl/algorithms/ppo.py`

Changes:
- Separate methods:
  - `get_action_and_logprob(local_obs)`
  - `get_central_value(global_state)`
- Update optimizer step to consume minibatch keys:
  - actor: local obs/actions/logprobs/advantages
  - critic: global states/returns/old central values
- Keep clipping and entropy behavior aligned with current PPO defaults.

Acceptance:
- No shape mismatch between actor and critic pathways.

### Step 4 - Trainer Integration

Files:
- `examples/train.py`

Changes:
- Store `global_state` from vecenv payload during rollout.
- Bootstrap `next_central_value` at rollout end.
- Run GAE/returns using central value estimates.
- Retain existing checkpoint and logging conventions.

Acceptance:
- End-to-end training loop runs with centralized critic enabled.

## Staged Rollout / Safety Gates

1. **Plumb-only gate**: pass central state through vecenv and log shape checks.
2. **Shadow-critic gate**: train central critic loss while keeping current actor updates.
3. **GAE switch gate**: switch advantages/returns to central critic outputs.
4. **Full MAPPO gate**: remove local critic dependence in PPO update.

## Metrics to Watch

- Policy:
  - capture rate
  - flag pickup conversion
  - OOB entry and dwell
- Optimization:
  - value loss stability
  - explained variance (central critic)
  - KL and entropy traces

## Risks

- Info-plumbing overhead if global state serialization is not zero-copy.
- Advantage semantics mismatch if rewards remain fully individual while critic is centralized.
- Training instability during critic switch-over.

## Non-Goals (for first MAPPO milestone)

- Team-shared actor parameter tying.
- Opponent modeling head.
- RNN memory or sequence batching.
