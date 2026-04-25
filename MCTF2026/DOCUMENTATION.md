# MCTF — Technical overview

High-level description of this repository for engineers onboarding to the stack. Step-by-step setup and commands live in [README.md](README.md); CLI flags for training are documented via `python examples/train.py --help`.

## What this project is

**simpleMARL** is a compact multi-agent RL codebase oriented around **independent PPO** policies (one network per agent) and **vectorized rollouts** for throughput. It is packaged as a small library (`simplemarl`) plus **examples** that target the MCTF 2026 PyQuaticus scenario: six agents, competition config, shared environment API.

## Role in the MCTF stack

PyQuaticus supplies the **simulation and competition environment**; simpleMARL supplies **training machinery** (rollout collection, PPO updates, logging). The example training script wires PyQuaticus’ competition env to subprocess-backed vec envs and per-agent buffers and optimizers. Evaluation is handled by a separate example that loads checkpoints into the same env family.

## Architecture (conceptual)

Rollouts are gathered in parallel through a **vectorized environment** layer. Each trained agent has an on-policy **buffer** and a **PPO** instance; the loop collects transitions, computes advantages, and applies PPO epochs. The design favors clarity and easy swapping of env or algorithm code over a heavy framework.

A **Gymnasium ↔ PettingZoo** wrapper exists for interoperability where parallel multi-agent APIs are needed; the main training path is driven by the competition env and vec env abstraction.

## Technology choices

- **PyTorch** for models and optimization  
- **Gymnasium** / **PettingZoo** for env interfaces  
- **tyro** for configuration from the training entrypoint  
- **TensorBoard** for run metrics  
- Optional **`ray[default]`** extra in packaging for environments that want Ray alongside the same install; the current PyQuaticus training example does not depend on it  

## Dependencies outside this repo

Training examples require **PyQuaticus** on the **`mctf2026`** branch, installed into the **same Python environment** as simpleMARL so a single interpreter sees both packages.

## Scope and non-goals

The library is intentionally minimal: it is not a general MARL framework with pluggable trainers, schedulers, and distributed orchestration built in. Extensions (different algorithms, centralized critics, Ray-based scaling) are expected to build on the existing vec env, buffer, and PPO pieces rather than being fully abstracted upfront.
