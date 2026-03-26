import torch
import torch.nn as nn
from torch.distributions import Categorical
import numpy as np
import os

class RolloutBuffer:
    def __init__(self):
        self.actions = []
        self.states = []
        self.logprobs = []
        self.rewards = []
        self.is_terminals = []
        self.action_masks = []

    def clear(self):
        del self.actions[:]
        del self.states[:]
        del self.logprobs[:]
        del self.rewards[:]
        del self.is_terminals[:]
        del self.action_masks[:]

class ActorCriticOneHot(nn.Module):
    def __init__(self, size=4, action_size=4, num_channels=16):
        super(ActorCriticOneHot, self).__init__()
        self.size = size
        
        # Shared Feature Extractor designed for 16-channel input
        self.conv = nn.Sequential(
            nn.Conv2d(num_channels, 128, kernel_size=2, stride=1),
            nn.ReLU(),
            nn.Conv2d(128, 256, kernel_size=2, stride=1),
            nn.ReLU(),
        )
        conv_out_size = 256 * (size - 2) * (size - 2)
        
        # Actor network (Policy)
        self.actor = nn.Sequential(
            nn.Linear(conv_out_size, 512),
            nn.ReLU(),
            nn.Linear(512, action_size)
            # Softmax will be applied after mask in act/evaluate
        )
        
        # Critic network (Value)
        self.critic = nn.Sequential(
            nn.Linear(conv_out_size, 512),
            nn.ReLU(),
            nn.Linear(512, 1)
        )

    def forward(self):
        raise NotImplementedError
        
    def act(self, state, action_mask=None, exploration=True):
        # state is expected to be (batch, 16, 4, 4)
        if len(state.shape) == 3:
            state = state.unsqueeze(0)
            
        features = self.conv(state).view(state.size(0), -1)
        logits = self.actor(features)
        
        if action_mask is not None:
            invalid_mask = action_mask < 0.5
            logits = logits.masked_fill(invalid_mask, -1e9)
            
        action_probs = torch.softmax(logits, dim=-1)
        
        if exploration:
            dist = Categorical(action_probs)
            action = dist.sample()
            return action.item(), dist.log_prob(action)
        else:
            action = torch.argmax(action_probs, dim=-1)
            return action.item(), None
        
    def evaluate(self, state, action, action_mask=None):
        if len(state.shape) == 3:
            state = state.unsqueeze(0)
            
        features = self.conv(state).view(state.size(0), -1)
        
        logits = self.actor(features)
        if action_mask is not None:
            invalid_mask = action_mask < 0.5
            logits = logits.masked_fill(invalid_mask, -1e9)
            
        action_probs = torch.softmax(logits, dim=-1)
        dist = Categorical(action_probs)
        
        action_logprobs = dist.log_prob(action)
        dist_entropy = dist.entropy()
        state_values = self.critic(features)
        
        return action_logprobs, state_values, dist_entropy

class ActorCritic(nn.Module):
    def __init__(self, size=4, action_size=4):
        super(ActorCritic, self).__init__()
        self.size = size
        
        # Shared Feature Extractor
        self.conv = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=2, stride=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=2, stride=1),
            nn.ReLU(),
        )
        conv_out_size = 128 * (size - 2) * (size - 2)
        
        # Actor network (Policy)
        self.actor = nn.Sequential(
            nn.Linear(conv_out_size, 256),
            nn.ReLU(),
            nn.Linear(256, action_size)
            # Softmax will be applied after mask in act/evaluate
        )
        
        # Critic network (Value)
        self.critic = nn.Sequential(
            nn.Linear(conv_out_size, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )

    def forward(self):
        raise NotImplementedError
        
    def act(self, state, action_mask=None, exploration=True):
        x = state.view(-1, 1, self.size, self.size)
        features = self.conv(x).view(x.size(0), -1)
        logits = self.actor(features)
        
        if action_mask is not None:
            # 1.0 is valid, 0.0 is invalid. Mask out invalid actions with very large negative number
            invalid_mask = action_mask < 0.5
            logits = logits.masked_fill(invalid_mask, -1e9)
            
        action_probs = torch.softmax(logits, dim=-1)
        
        if exploration:
            dist = Categorical(action_probs)
            action = dist.sample()
            return action.item(), dist.log_prob(action)
        else:
            action = torch.argmax(action_probs, dim=-1)
            return action.item(), None
        
    def evaluate(self, state, action, action_mask=None):
        x = state.view(-1, 1, self.size, self.size)
        features = self.conv(x).view(x.size(0), -1)
        
        logits = self.actor(features)
        if action_mask is not None:
            invalid_mask = action_mask < 0.5
            logits = logits.masked_fill(invalid_mask, -1e9)
            
        action_probs = torch.softmax(logits, dim=-1)
        dist = Categorical(action_probs)
        
        action_logprobs = dist.log_prob(action)
        dist_entropy = dist.entropy()
        state_values = self.critic(features)
        
        return action_logprobs, state_values, dist_entropy

class PPOAgent:
    def __init__(self, size=4, lr_actor=3e-4, lr_critic=1e-3, gamma=0.99, K_epochs=4, eps_clip=0.2, use_one_hot=True):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device} | One-Hot Mode: {use_one_hot}")
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.K_epochs = K_epochs
        
        self.buffer = RolloutBuffer()
        
        if use_one_hot:
            self.policy = ActorCriticOneHot(size, 4, num_channels=16).to(self.device)
            self.policy_old = ActorCriticOneHot(size, 4, num_channels=16).to(self.device)
        else:
            self.policy = ActorCritic(size, 4).to(self.device)
            self.policy_old = ActorCritic(size, 4).to(self.device)
            
        self.optimizer = torch.optim.Adam([
            {'params': self.policy.conv.parameters(), 'lr': lr_actor},
            {'params': self.policy.actor.parameters(), 'lr': lr_actor},
            {'params': self.policy.critic.parameters(), 'lr': lr_critic}
        ])

        self.policy_old.load_state_dict(self.policy.state_dict())
        self.MseLoss = nn.MSELoss()

    def select_action(self, state, action_mask=None, exploration=True):
        with torch.no_grad():
            state = torch.FloatTensor(state).to(self.device).unsqueeze(0)
            if action_mask is not None:
                action_mask_tensor = torch.FloatTensor(action_mask).to(self.device).unsqueeze(0)
            else:
                action_mask_tensor = None
                
            action, action_logprob = self.policy_old.act(state, action_mask=action_mask_tensor, exploration=exploration)
            
            if exploration:
                self.buffer.states.append(state)
                self.buffer.actions.append(action)
                self.buffer.logprobs.append(action_logprob)
                if action_mask_tensor is not None:
                    self.buffer.action_masks.append(action_mask_tensor)
                
            return action
            
    def update(self):
        # Monte Carlo estimate of returns
        rewards = []
        discounted_reward = 0
        for reward, is_terminal in zip(reversed(self.buffer.rewards), reversed(self.buffer.is_terminals)):
            if is_terminal:
                discounted_reward = 0
            discounted_reward = reward + (self.gamma * discounted_reward)
            rewards.insert(0, discounted_reward)
            
        # Normalizing the rewards
        rewards = torch.tensor(rewards, dtype=torch.float32).to(self.device)
        if len(rewards) > 1 and rewards.std() > 1e-5:
            rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-7)
            
        # Convert list to tensor
        old_states = torch.squeeze(torch.stack(self.buffer.states, dim=0)).detach().to(self.device)
        old_actions = torch.squeeze(torch.tensor(self.buffer.actions)).detach().to(self.device)
        old_logprobs = torch.squeeze(torch.stack(self.buffer.logprobs, dim=0)).detach().to(self.device)
        
        # Action masks
        if len(self.buffer.action_masks) > 0:
            old_action_masks = torch.squeeze(torch.stack(self.buffer.action_masks, dim=0)).detach().to(self.device)
        else:
            old_action_masks = None
        
        # Optimize policy for K epochs
        for _ in range(self.K_epochs):
            # Evaluating old actions and values
            logprobs, state_values, dist_entropy = self.policy.evaluate(old_states, old_actions, action_mask=old_action_masks)
            
            # Match state_values tensor dimensions with rewards tensor
            state_values = torch.squeeze(state_values)
            
            # Finding the ratio (pi_theta / pi_theta__old)
            ratios = torch.exp(logprobs - old_logprobs)

            # Finding Surrogate Loss
            advantages = rewards - state_values.detach()
            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantages
            
            # final loss of clipped objective PPO
            loss = -torch.min(surr1, surr2) + 0.5 * self.MseLoss(state_values, rewards) - 0.01 * dist_entropy
            
            # take gradient step
            self.optimizer.zero_grad()
            loss.mean().backward()
            self.optimizer.step()
            
        # Copy new weights into old policy
        self.policy_old.load_state_dict(self.policy.state_dict())
        self.buffer.clear()

    def save_model(self, file_path):
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        torch.save(self.policy_old.state_dict(), file_path)

    def load_model(self, file_path):
        self.policy_old.load_state_dict(torch.load(file_path, map_location=self.device))
        self.policy.load_state_dict(self.policy_old.state_dict())