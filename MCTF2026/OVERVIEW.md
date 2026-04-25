# MCTF 2026 — technical overview (front door)

This file is meant as a **high-level orientation**: what the stack is, how pieces fit, and how **2026** differs from **2025**. It is not a full internal dump—setup lives in [README.md](README.md), and a slightly deeper (still bounded) architecture pass lives in [DOCUMENTATION.md](DOCUMENTATION.md). Training CLI details: `python examples/train.py --help`.

---

## What this repo is

**Maritime Capture the Flag (MCTF)** is a multi-agent competition in a maritime sim. Here, **PyQuaticus** provides the **environment and 2026 competition wiring**; **simpleMARL** (`simplemarl`) provides **training**: independent **PPO** policies (one network per agent), vectorized rollouts, buffers, and logging—PyTorch-first, with Gymnasium / PettingZoo where needed.

---

## Stack at a glance

| Piece | Role |
| --- | --- |
| PyQuaticus (`mctf2026` branch) | Simulation, `CompPyquaticusEnv`, `mctf26_config`, competition API |
| simpleMARL | Vec envs, per-agent PPO, TensorBoard; optional `ray` extra unused by the default PyQuaticus example |
| Examples | `examples/train.py` wires the competition env to subprocess vec envs and training loop |

**Team scale:** The current training example targets the **2026** competition layout (**six agents** in the standard config), not the 3v3-only story some 2025 docs emphasize.

---

## 2026 vs 2025 (directional)

Compared to the **MCTF2025** codebase (HRL-focused monorepo with Ray/RLlib-oriented flows), **this** repo is a deliberate pivot in **shape and default training path**:

| Topic | 2025 (typical MCTF2025 layout) | 2026 (this repo) |
| --- | --- | --- |
| **Paradigm** | **Hierarchical RL**—options, meta-controller, staged/policy-bank artifacts | **Flat multi-agent PPO**—independent policies, one training loop |
| **Framework** | **Ray RLlib**-style training entrypoints and checkpoints | **Custom PPO** in PyTorch; no RLlib on the main path |
| **Repo focus** | Wider surface (`hrl`, scripts, notebooks, Ray harnesses) | **Library + examples** tied to PyQuaticus **2026** |
| **Sim branch** | 2025 / AAMAS-era PyQuaticus docs and flows | PyQuaticus **`mctf2026`** + **`mctf26_config`** |
| **Goal** | Rich HRL experimentation | **Clarity and fast iteration** on top of vec env + PPO primitives |

**One line:** 2025 leaned **hierarchy + RLlib/Ray**; 2026 standardizes on **PyQuaticus 2026 + lightweight independent PPO** for a straight path from sim to policies.

---

## Where to go next

| Need | Go to |
| --- | --- |
| Install PyQuaticus + simpleMARL | [README.md](README.md) |
| Architecture and non-goals (still not a dump) | [DOCUMENTATION.md](DOCUMENTATION.md) |
| Train | `examples/train.py` |
| Eval / visualize checkpoints | `load_pyquaticus.py` (see README) |
