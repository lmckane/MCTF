# PyQuaticus and simpleMARL for MCTF'26

This repository contains the setup and training instructions for the Maritime Capture the Flag (MCTF) 2026 competition, utilizing the `pyquaticus` simulation environment and `simpleMARL` for reinforcement learning.

For a short technical orientation (including how 2026 differs from 2025), see [OVERVIEW.md](OVERVIEW.md).

<p align="center">
  <a href="https://www.mctf26.com/">
    <img src="https://img.shields.io/badge/Watch%20the%20Video-MCTF'26-red?style=for-the-badge&logo=youtube" alt="Watch the video"/>
  </a>
</p>

## ⚙️ Installation and Setup

Follow these steps to prepare your development environment.

### 1. Install `pyquaticus`

1.  Clone the repository from GitHub:
    ```shell
    git clone git@github.com:mit-ll-trusted-autonomy/pyquaticus.git
    ```
2.  Navigate into the newly created directory:
    ```shell
    cd pyquaticus
    ```
3.  Check out the `mctf2026` branch:
    ```shell
    git checkout mctf2026
    ```
4.  Install the package in editable mode:
    ```shell
    pip install -e .
    ```

> **⚠️ Note on `pymoos` Installation**
>
> If you encounter an error related to `pymoos` during the installation, you will need to manually edit the `pyproject.toml` file. Locate the `pymoos` entry and comment it out by adding a `#` at the beginning of the line.

### 2. Install `simpleMARL`

1.  Clone the `simpleMARL` repository:
    ```shell
    git clone git@github.com:john-kliem/simpleMARL.git
    ```
2.  Navigate into the `simpleMARL` directory:
    ```shell
    cd simpleMARL
    ```
3.  Install the package:
    ```shell
    pip install -e .
    ```

## 🤖 Training the Agents

Now that the environment is set up, you can begin training your reinforcement learning agents.

1.  Navigate to the examples directory within `simpleMARL`:
    ```shell
    cd examples
    ```
2.  **Update Training Parameters**:
    Before launching, open the `train.py` script and configure the parameters for your session. The current implementation uses **Individual PPO**.

    *   `num_workers`: Adjust to match your computer's available CPU cores.
    *   `num_envs`: Set the number of parallel environments per worker. For `pyquaticus`, a value of `1` works best.
    *   `total_timesteps`: Define the maximum number of steps for the entire training run.
    *   See the script for other configuration parameters for `train` and `PPO`.

3.  **Start Training**:
    Execute the training script from your terminal.
    ```shell
    python train.py
    ```

## 📈 Evaluating and Visualizing Results

### View Training Curves with TensorBoard

1.  Launch TensorBoard and point it to the directory containing the training logs:
    ```shell
    tensorboard --logdir runs
    ```
2.  Open your browser and go to `http://localhost:6006` to view the training curves, such as rewards and episode lengths.

### Visualize a Saved Checkpoint

1.  Run the `load_pyquaticus.py` script to see your trained agents in action.
2.  Provide the paths to the model checkpoints for each agent. Replace `step_XX` with the specific step number of the checkpoint you wish to load.

    ```shell
    python load_pyquaticus.py ./models/agent_0/step_XX ./models/agent_1/step_XX ./models/agent_2/step_XX
    ```
