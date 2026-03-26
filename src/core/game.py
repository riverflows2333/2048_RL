import numpy as np
import random


class Game2048:
    def __init__(self, size=4):
        self.size = size
        self.grid = np.zeros((size, size), dtype=int)
        self.score = 0

        # Matrix to encourage higher values in the bottom-right corner.
        # This weight matrix increases serpentinely or simply from top-left to bottom-right.
        self.weight_matrix = np.array(
            [
            [1, 2, 4, 6], 
            [2, 4, 6, 8], 
            [4, 6, 8, 10], 
            [6, 8, 10, 12]], 
            dtype=float
        )

        self.reset()

    def reset(self):
        """Reset the game board."""
        self.grid = np.zeros((self.size, self.size), dtype=int)
        self.score = 0
        self.add_random_tile()
        self.add_random_tile()
        return self.grid.copy()

    def add_random_tile(self):
        """Add a random tile (2 or 4) to an empty spot."""
        empty_cells = list(zip(*np.where(self.grid == 0)))
        if empty_cells:
            row, col = random.choice(empty_cells)
            self.grid[row, col] = 4 if random.random() < 0.1 else 2

    def compress(self, grid):
        """Move all non-zero tiles to the left."""
        new_grid = np.zeros((self.size, self.size), dtype=int)
        for i in range(self.size):
            pos = 0
            for j in range(self.size):
                if grid[i, j] != 0:
                    new_grid[i, pos] = grid[i, j]
                    pos += 1
        return new_grid

    def merge(self, grid, current_action=None):
        """Merge adjacent identical tiles.
        We apply a positional weight multiplier to the merge reward if an action is provided.
        Because merge operates on rows from left to right, we map (i, j) back to true grid coordinates
        based on current_action to fetch the correct multiplier from weight_matrix.
        """
        reward = 0
        for i in range(self.size):
            for j in range(self.size - 1):
                if grid[i, j] == grid[i, j + 1] and grid[i, j] != 0:
                    grid[i, j] *= 2
                    grid[i, j + 1] = 0

                    base_reward = np.log2(grid[i, j])
                    multiplier = 1.0

                    if current_action is not None:
                        # Depending on the action and operations performed BEFORE merge:
                        # 0: UP (transpose, compress, merge)
                        # 1: DOWN (transpose, reverse, compress, merge)
                        # 2: LEFT (compress, merge)
                        # 3: RIGHT (reverse, compress, merge)

                        # Let's map (i, j) back to the true grid shape to get standard weight.
                        # i is the row index in the transformed grid, j is the col index.

                        r, c = i, j
                        if current_action == 0:  # UP (transposed)
                            true_r, true_c = c, r
                        elif current_action == 1:  # DOWN (transposed, reversed)
                            true_r, true_c = self.size - 1 - c, r
                        elif current_action == 2:  # LEFT
                            true_r, true_c = r, c
                        elif current_action == 3:  # RIGHT (reversed)
                            true_r, true_c = r, self.size - 1 - c

                        multiplier = self.weight_matrix[true_r, true_c]

                    reward += base_reward * multiplier * 0.1

        return grid, reward

    def reverse(self, grid):
        """Reverse the rows of the grid."""
        return np.fliplr(grid)

    def transpose(self, grid):
        """Transpose the grid."""
        return np.transpose(grid)

    def step(self, action):
        """
        Apply an action to the game state.
        Actions: 0: UP, 1: DOWN, 2: LEFT, 3: RIGHT
        Returns: next_state, reward, done, info
        """
        original_grid = self.grid.copy()
        reward = 0

        # Prepare grid based on direction
        if action == 0:  # UP
            self.grid = self.transpose(self.grid)
            self.grid = self.compress(self.grid)
            self.grid, reward = self.merge(self.grid, current_action=action)
            self.grid = self.compress(self.grid)
            self.grid = self.transpose(self.grid)
        elif action == 1:  # DOWN
            self.grid = self.transpose(self.grid)
            self.grid = self.reverse(self.grid)
            self.grid = self.compress(self.grid)
            self.grid, reward = self.merge(self.grid, current_action=action)
            self.grid = self.compress(self.grid)
            self.grid = self.reverse(self.grid)
            self.grid = self.transpose(self.grid)
        elif action == 2:  # LEFT
            self.grid = self.compress(self.grid)
            self.grid, reward = self.merge(self.grid, current_action=action)
            self.grid = self.compress(self.grid)
        elif action == 3:  # RIGHT
            self.grid = self.reverse(self.grid)
            self.grid = self.compress(self.grid)
            self.grid, reward = self.merge(self.grid, current_action=action)
            self.grid = self.compress(self.grid)
            self.grid = self.reverse(self.grid)

        self.score += np.log2(np.max(self.grid)) if np.max(self.grid) > 0 else 0

        # ==========================================
        # RL Reward Shaping
        # ==========================================
        # Strategy 1: Directional Bias
        # Penalize upward actions to encourage merging downwards
        if action == 0:  # UP
            reward -= 0.5
            
        # Strategy 2: Monotonicity Penalty
        # Penalize grid states that violate the "top-left to bottom-right" increasing order
        log2_grid = np.zeros_like(self.grid, dtype=float)
        nonzero_mask = self.grid > 0
        log2_grid[nonzero_mask] = np.log2(self.grid[nonzero_mask])
        
        # Calculate differences (Right - Left) and (Down - Up)
        row_diffs = np.diff(log2_grid, axis=1)
        col_diffs = np.diff(log2_grid, axis=0)
        
        # Sum up all the negative differences
        monotonicity_penalty = np.sum(row_diffs[row_diffs < 0]) + np.sum(col_diffs[col_diffs < 0])
        
        # Scale the penalty down slightly to blend well with the merge rewards
        reward += monotonicity_penalty * 0.1
        # ==========================================

        # Changed? Next add tile
        changed = not np.array_equal(original_grid, self.grid)
        if changed:
            self.add_random_tile()

        done = self.is_game_over()

        info = {"score": self.score, "max_tile": np.max(self.grid), "changed": changed}

        return self.grid.copy(), reward, done, info

    def get_valid_actions(self):
        """Return a list of valid actions (0: UP, 1: DOWN, 2: LEFT, 3: RIGHT)."""
        valid_actions = []
        for action in range(4):
            grid = self.grid.copy()
            if action == 0:  # UP
                grid = self.transpose(grid)
                grid = self.compress(grid)
                grid, _ = self.merge(grid)
                grid = self.compress(grid)
                grid = self.transpose(grid)
            elif action == 1:  # DOWN
                grid = self.transpose(grid)
                grid = self.reverse(grid)
                grid = self.compress(grid)
                grid, _ = self.merge(grid)
                grid = self.compress(grid)
                grid = self.reverse(grid)
                grid = self.transpose(grid)
            elif action == 2:  # LEFT
                grid = self.compress(grid)
                grid, _ = self.merge(grid)
                grid = self.compress(grid)
            elif action == 3:  # RIGHT
                grid = self.reverse(grid)
                grid = self.compress(grid)
                grid, _ = self.merge(grid)
                grid = self.compress(grid)
                grid = self.reverse(grid)

            if not np.array_equal(self.grid, grid):
                valid_actions.append(action)
        return valid_actions

    def is_game_over(self):
        """Check if there are any valid moves left."""
        if np.any(self.grid == 0):
            return False

        for i in range(self.size):
            for j in range(self.size - 1):
                if (
                    self.grid[i, j] == self.grid[i, j + 1]
                    or self.grid[j, i] == self.grid[j + 1, i]
                ):
                    return False
        return True
