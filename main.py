import os
import argparse
import time
from src.env.env_2048 import Env2048
from src.agent.ppo import PPOAgent
from src.logger.logger import Logger
import numpy as np
import torch
from tqdm import tqdm
import matplotlib.pyplot as plt

def train():
    env = Env2048(size=4)
    agent = PPOAgent(size=env.size)
    logger = Logger()
    
    episodes = 100000
    update_timestep = 2000
    time_step = 0
    
    scores_history = []
    max_tiles_history = []
    
    for e in range(episodes):
        state, info = env.reset()
        done = False
        step = 0
        total_reward = 0
        
        while not done:
            action = agent.select_action(state, action_mask=info.get('action_mask'), exploration=True)
            next_state, reward, done, _, info = env.step(action)
            
            agent.buffer.rewards.append(reward)
            agent.buffer.is_terminals.append(done)
            
            state = next_state
            total_reward += reward
            step += 1
            time_step += 1
            
            # Update PPO agent
            if time_step % update_timestep == 0:
                agent.update()
            
        logger.log_episode(e, env.game.score, info['max_tile'], step)
        
        scores_history.append(env.game.score)
        max_tiles_history.append(info['max_tile'])
        
        # Save model occasionally
        if (e + 1) % 100 == 0:
            agent.save_model("models/ppo_2048_latest.pth")

    print("Training finished! Plotting and saving history...")
    os.makedirs("imgs", exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
    
    ax1.plot(scores_history, label="Score", color="blue", alpha=0.6)
    ax1.set_title("Training History - Score")
    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Score")
    ax1.legend()
    ax1.grid(True)
    
    ax2.plot(max_tiles_history, label="Max Tile", color="red", alpha=0.6)
    ax2.set_title("Training History - Max Tile")
    ax2.set_xlabel("Episode")
    ax2.set_ylabel("Max Tile")
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig("imgs/training_history.png")
    plt.close()
    print("Training history plot saved to imgs/training_history.png")

def play(model_path):
    env = Env2048(size=4)
    # in play mode, prevent long infinite loops
    env.max_invalid_moves = 5
    agent = PPOAgent(size=env.size)
    
    if os.path.exists(model_path):
        agent.load_model(model_path)
        print(f"Loaded model from {model_path}")
    else:
        print("Model file not found. Playing with random weights.")
        
    logger = Logger()
    state, info = env.reset()
    done = False
    step = 0
    
    while not done:
        action = agent.select_action(state, action_mask=info.get('action_mask'), exploration=False)
        next_state, reward, done, _, info = env.step(action)
        state = next_state
        step += 1
        
        logger.print_grid(env.game.grid, env.game.score, step=step, action=action)
        if not info['changed']:
            print(f"Agent chose invalid action. Invalid move count: {env.invalid_moves_count}/{env.max_invalid_moves}")
        
        time.sleep(0.1)
        
    print("Game Over!")
        
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="2048 RL Agent")
    parser.add_argument('--mode', type=str, default='train', choices=['train', 'play'], help='Mode to run: train or play')
    parser.add_argument('--model', type=str, default='models/ppo_2048_latest.pth', help='Path to model to load for playing')
    
    args = parser.parse_args()
    
    if args.mode == 'train':
        train()
    else:
        play(args.model)
