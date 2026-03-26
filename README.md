# 2048-RL

A robust implementation of a Deep Reinforcement Learning agent playing the classic **2048** puzzle game, trained using **Proximal Policy Optimization (PPO)**.

This project integrates custom reward shaping, action masking, and an advanced Convolutional Neural Network (CNN) architecture leveraging One-Hot encoded state spaces to consistently achieve the 2048 tile and beyond.

## 🚀 Features

- **Custom Environment**: A fast, standard 2048 game engine wrapped in OpenAI `Gymnasium`.
- **Advanced State Representation**: 16-channel One-Hot Encoding mapping powers of 2 directly into 3D tensors `(16, 4, 4)` for CNN spatial feature extraction.
- **Action Masking**: Dynamically intercepts illegal actions before PPO policy sampling, ensuring zero wasted steps and preventing infinite deadlocks.
- **Reward Shaping**:
    - *Merge Multiplier*: Scales merge rewards by their location, heavily incentivizing the bottom-right corner.
    - *Monotonicity Penalty*: Analyzes right/down tile differences to strictly penalize non-monotonic arrangements.
    - *Directional Bias*: Lightweight negative penalty on the 'UP' action to encourage a bottom-heavy grid.
- **Self-contained RL Algorithm**: A custom PyTorch implementation of the `PPO` algorithm using a dual-CNN Actor-Critic network.
- **Visualizer & Logger**: Clear console output and built-in Matplotlib training history generators.

## 📁 Project Structure

```text
.
├── main.py                 # Entry point for training and testing
├── pyproject.toml          # Project configuration & Dependencies
├── README.md               # You are here
└── src
    ├── agent
    │   ├── ppo.py          # PPO Actor-Critic and Rollout buffer
    │   └── dqn.py          # (Legacy) Standard DQN approach
    ├── core
    │   └── game.py         # The core 2048 sliding/merging engine
    ├── env
    │   └── env_2048.py     # Gymnasium environment wrapper
    └── logger
        └── logger.py       # Console printing and formatting
```

## 🛠️ Installation

Requirements: Python 3.10+, PyTorch with CUDA (Recommended).

Using Anaconda (recommended):
```bash
conda create -n py312 python=3.12
conda activate py312
pip install -e .
```
*(Or install manually: `pip install torch numpy gymnasium matplotlib tqdm`)*

## 🎮 Usage

### Training the Agent
To start training the PPO agent from scratch:
```bash
python main.py --mode train
```
The script runs for 100,000 episodes by default and saves checkpoints in `models/`. A generated Matplotlib plot will be stored in `imgs/` to monitor score progression.

### Watching the Agent Play
To see the model in action using a pre-trained weight:
```bash
python main.py --mode play --model models/ppo_2048_latest.pth
```
The game grid, score, and applied actions will render directly to your terminal.

## 🧠 Approach Evolution

Initially, this project utilized DQN, which suffered strongly from "Policy Collapse" (repeatedly choosing a single direction into a wall) when spatial complexities increased. Moving to the continuous probability distributions of Actor-Critic (`PPO`) together with `Action Masking` completely solved deadlocks via policy Entropy, allowing for much deeper strategic exploration. Adding `One-Hot Encoding` and `Monotonicity Penalties` pushed the peak performance to stably solve 1024/2048 layouts.

