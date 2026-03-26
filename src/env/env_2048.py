import gymnasium as gym
import numpy as np
from gymnasium import spaces

from src.core.game import Game2048

class Env2048(gym.Env):
    """
    OpenAI Gym Environment wrapper for 2048 game core.
    
    Actions:
    0: UP
    1: DOWN
    2: LEFT
    3: RIGHT
    
    Observations:
    The 4x4 grid flattened, log2 scaled to keep values small for NN input.
    """
    metadata = {'render_modes': ['console']}

    def __init__(self, size=4, render_mode=None, max_invalid_moves=100):
        super(Env2048, self).__init__()
        self.size = size
        self.game = Game2048(self.size)
        self.render_mode = render_mode
        self.action_space = spaces.Discrete(4)
        self.max_invalid_moves = max_invalid_moves
        self.invalid_moves_count = 0
        
        # State space: One-hot encoded 16 channels, max value 2^16.
        # Shape: (16, size, size) to match PyTorch (C, H, W) naturally.
        self.observation_space = spaces.Box(
            low=0, 
            high=1, 
            shape=(16, self.size, self.size), 
            dtype=np.float32
        )

    def _get_obs(self):
        # Apply Log2 scaling to non-zero elements
        # Generate Log2 grid: values 0 to 16
        log2_grid = np.zeros_like(self.game.grid, dtype=int)
        nonzero_mask = self.game.grid > 0
        log2_grid[nonzero_mask] = np.log2(self.game.grid[nonzero_mask]).astype(int)
        
        # Create one-hot encoded state of shape (16, 4, 4)
        # Channel i represents log2 value (i+1). 
        # i=0 -> 2^1=2, i=1 -> 2^2=4 ... i=15 -> 2^16=65536
        obs = np.zeros((16, self.size, self.size), dtype=np.float32)
        for i in range(16):
            # i+1 corresponds to log2 values 1 through 16
            obs[i, :, :] = (log2_grid == (i + 1)).astype(np.float32)
        
        return obs

    def get_action_mask(self):
        valid_actions = self.game.get_valid_actions()
        mask = np.zeros(self.action_space.n, dtype=np.float32)
        for a in valid_actions:
            mask[a] = 1.0
        return mask

    def step(self, action):
        grid, reward, done, info = self.game.step(action)
        
        # Track invalid moves to prevent infinite loops
        if not info['changed']:
            self.invalid_moves_count += 1
        else:
            self.invalid_moves_count = 0
            
        if self.invalid_moves_count >= self.max_invalid_moves:
            done = True
            reward -= 10  # extra penalty for ending game by freezing
            
        obs = self._get_obs()
        info['action_mask'] = self.get_action_mask()
        return obs, reward, done, False, info

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.game.reset()
        self.invalid_moves_count = 0
        obs = self._get_obs()
        info = {
            'score': self.game.score,
            'max_tile': np.max(self.game.grid),
            'changed': True,
            'action_mask': self.get_action_mask()
        }
        return obs, info

    def render(self):
        if self.render_mode == 'console':
            print("-" * 17)
            for row in self.game.grid:
                print("|" + "|".join([f"{v:^3}" if v != 0 else "   " for v in row]) + "|")
            print("-" * 17)
