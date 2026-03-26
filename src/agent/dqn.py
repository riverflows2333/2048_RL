import torch
import torch.nn as torch_nn
import torch.optim as torch_optim
import numpy as np
import random
from collections import deque

class DQN(torch_nn.Module):
    def __init__(self, size=4, action_size=4):
        super(DQN, self).__init__()
        self.size = size
        # Added Convolutional Layers to capture 2048 spatial features
        self.conv = torch_nn.Sequential(
            torch_nn.Conv2d(1, 64, kernel_size=2, stride=1),
            torch_nn.ReLU(),
            torch_nn.Conv2d(64, 128, kernel_size=2, stride=1),
            torch_nn.ReLU(),
        )
        
        # Calculate conv output size: 4x4 -> 3x3 -> 2x2
        conv_out_size = 128 * (size - 2) * (size - 2)
        
        self.fc = torch_nn.Sequential(
            torch_nn.Flatten(),
            torch_nn.Linear(conv_out_size, 256),
            torch_nn.ReLU(),
            torch_nn.Linear(256, action_size)
        )
        
    def forward(self, x):
        # x is (batch_size, size, size) or (1, size, size)
        # Reshape to add channel dimension (batch_size, 1, size, size)
        x = x.view(-1, 1, self.size, self.size)
        x = self.conv(x)
        return self.fc(x)

class DQNAgent:
    def __init__(self, size=4, lr=1e-3, gamma=0.99, batch_size=64,
                 epsilon=1.0, epsilon_min=0.01, epsilon_decay=0.995):
        self.size = size
        self.action_size = 4
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.learning_rate = lr
        self.batch_size = batch_size
        
        # Memory buffer
        self.memory = deque(maxlen=100000)
        
        # Determine device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        # Networks (Policy and Target)
        self.model = DQN(size, self.action_size).to(self.device)
        self.target_model = DQN(size, self.action_size).to(self.device)
        self.target_model.load_state_dict(self.model.state_dict())
        self.target_model.eval()
        
        self.optimizer = torch_optim.Adam(self.model.parameters(), lr=self.learning_rate)
        self.criterion = torch_nn.MSELoss()

    def update_target_network(self):
        self.target_model.load_state_dict(self.model.state_dict())
        
    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def act(self, state, exploration=True):
        if exploration and np.random.rand() <= self.epsilon:
            return random.randrange(self.action_size)
            
        state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            act_values = self.model(state)
        return torch.argmax(act_values, dim=1).item()

    def replay(self):
        if len(self.memory) < self.batch_size:
            return
            
        minibatch = random.sample(self.memory, self.batch_size)
        
        states = torch.FloatTensor(np.array([t[0] for t in minibatch])).to(self.device)
        actions = torch.LongTensor(np.array([t[1] for t in minibatch])).to(self.device)
        rewards = torch.FloatTensor(np.array([t[2] for t in minibatch])).to(self.device)
        next_states = torch.FloatTensor(np.array([t[3] for t in minibatch])).to(self.device)
        dones = torch.FloatTensor(np.array([t[4] for t in minibatch])).to(self.device)
        
        # Evaluate current states
        q_values = self.model(states)
        q_values_for_actions = q_values.gather(1, actions.unsqueeze(-1)).squeeze(-1)
        
        # Evaluate next states using Target Network
        with torch.no_grad():
            next_q_values = self.target_model(next_states).max(1)[0]
            target_q_values = rewards + (1 - dones) * self.gamma * next_q_values
            
        # Error and Gradient Descent
        loss = self.criterion(q_values_for_actions, target_q_values)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # Decay Epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

        return loss.item()

    def save_model(self, file_path):
        import os
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        torch.save(self.model.state_dict(), file_path)

    def load_model(self, file_path):
        self.model.load_state_dict(torch.load(file_path, map_location=self.device))
        self.update_target_network()
