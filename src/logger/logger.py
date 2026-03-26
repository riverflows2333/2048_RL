import os

class Logger:
    def __init__(self):
        self.action_names = {0: "UP", 1: "DOWN", 2: "LEFT", 3: "RIGHT"}
        
    def clear_screen(self):
        os.system('cls' if os.name == 'nt' else 'clear')
        
    def print_grid(self, grid, score, episode=None, step=None, action=None):
        self.clear_screen()
        if episode is not None:
            print(f"Episode: {episode} | Step: {step}")
        if action is not None:
            print(f"Action Taken: {self.action_names.get(action, 'NONE')}")
        print(f"Score: {score}")
        print("-" * 25)
        for row in grid:
            print("|" + "|".join([f"{int(v):^5}" if v != 0 else "     " for v in row]) + "|")
        print("-" * 25)
        
    def log_episode(self, episode, score, max_tile, steps):
        print(f"Episode {episode} finished | Steps: {steps} | Score: {score} | Max Tile: {max_tile}")
