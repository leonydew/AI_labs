import gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from collections import deque
import random

env = gym.make("CartPole-v0").env
n_actions = env.action_space.n
state_dim = env.observation_space.shape[0]

class DQN(nn.Module):
    def __init__(self, state_dim, n_actions):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, 64)
        self.fc2 = nn.Linear(64, 64)
        self.out = nn.Linear(64, n_actions)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.out(x)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
policy_net = DQN(state_dim, n_actions).to(device)
target_net = DQN(state_dim, n_actions).to(device)
target_net.load_state_dict(policy_net.state_dict())
target_net.eval()

optimizer = optim.Adam(policy_net.parameters(), lr=1e-4)
memory = deque(maxlen=10000)
batch_size = 32
gamma = 0.99

def get_action(state, epsilon):
    if random.random() < epsilon:
        return random.randrange(n_actions)
    else:
        state = torch.FloatTensor(state).unsqueeze(0).to(device)
        with torch.no_grad():
            q_values = policy_net(state)
        return q_values.max(1)[1].item()

def optimize_model():
    if len(memory) < batch_size:
        return
    transitions = random.sample(memory, batch_size)
    batch = list(zip(*transitions))
    states = torch.FloatTensor(np.array(batch[0])).to(device)
    actions = torch.LongTensor(batch[1]).unsqueeze(1).to(device)
    rewards = torch.FloatTensor(batch[2]).to(device)
    next_states = torch.FloatTensor(np.array(batch[3])).to(device)
    dones = torch.FloatTensor(batch[4]).to(device)

    current_q = policy_net(states).gather(1, actions).squeeze()
    with torch.no_grad():
        next_q = target_net(next_states).max(1)[0]
        target_q = rewards + (1 - dones) * gamma * next_q
    loss = F.mse_loss(current_q, target_q)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

epsilon = 0.5
for epoch in range(1000):
    state = env.reset()
    total_reward = 0
    for t in range(200):
        action = get_action(state, epsilon)
        next_state, reward, done, _ = env.step(action)
        memory.append((state, action, reward, next_state, float(done)))
        state = next_state
        total_reward += reward
        optimize_model()
        if done:
            break
    if epoch % 10 == 0:
        target_net.load_state_dict(policy_net.state_dict())
    epsilon *= 0.99
    print(f"Epoch {epoch}, reward: {total_reward:.1f}, eps: {epsilon:.3f}")
    if total_reward > 300:
        print("You win!")
        break