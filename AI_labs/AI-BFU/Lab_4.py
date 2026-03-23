import gym
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
import random
from IPython.display import clear_output

# 1. Класс QLearningAgent
class QLearningAgent:
    def __init__(self, alpha, epsilon, discount, get_legal_actions):
        self.get_legal_actions = get_legal_actions
        self._qvalues = defaultdict(lambda: defaultdict(lambda: 0))
        self.alpha = alpha
        self.epsilon = epsilon
        self.discount = discount

    def get_qvalue(self, state, action):
        return self._qvalues[state][action]

    def set_qvalue(self, state, action, value):
        self._qvalues[state][action] = value

    def get_value(self, state):
        possible_actions = self.get_legal_actions(state)
        if len(possible_actions) == 0:
            return 0.0
        q_values = [self.get_qvalue(state, a) for a in possible_actions]
        return max(q_values)

    def update(self, state, action, reward, next_state):
        gamma = self.discount
        lr = self.alpha
        q_val = self.get_qvalue(state, action)
        next_val = self.get_value(next_state)
        new_q = (1 - lr) * q_val + lr * (reward + gamma * next_val)
        self.set_qvalue(state, action, new_q)

    def get_best_action(self, state):
        possible_actions = self.get_legal_actions(state)
        if len(possible_actions) == 0:
            return None
        q_values = [self.get_qvalue(state, a) for a in possible_actions]
        best_idx = np.argmax(q_values)
        return possible_actions[best_idx]

    def get_action(self, state):
        possible_actions = self.get_legal_actions(state)
        if len(possible_actions) == 0:
            return None
        if random.random() < self.epsilon:
            return random.choice(possible_actions)
        else:
            return self.get_best_action(state)

# 2. Обучение на Taxi-v3
env = gym.make("Taxi-v3").env
agent = QLearningAgent(alpha=0.5, epsilon=0.25, discount=0.99,
                       get_legal_actions=lambda s: range(env.action_space.n))

def play_and_train(env, agent, t_max=10**4):
    total_reward = 0.0
    s = env.reset()
    for t in range(t_max):
        a = agent.get_action(s)
        next_s, r, done, _ = env.step(a)
        agent.update(s, a, r, next_s)
        s = next_s
        total_reward += r
        if done:
            break
    return total_reward

rewards = []
for i in range(1000):
    rewards.append(play_and_train(env, agent))
    agent.epsilon *= 0.99
    if i % 100 == 0:
        clear_output(True)
        plt.title('eps = {:.2e}, mean reward = {:.1f}'.format(agent.epsilon, np.mean(rewards[-10:])))
        plt.plot(rewards)
        plt.show()

# 3. Бинаризованные пространства состояний для CartPole
def make_env():
    return gym.make('CartPole-v0').env

env = make_env()
n_actions = env.action_space.n
print("first state:", env.reset())

# 4. Бинаризованная среда
from gym.core import ObservationWrapper

class Binarizer(ObservationWrapper):
    def observation(self, state):
        state = np.round(state, decimals=1)
        return tuple(state)

env = Binarizer(gym.make("CartPole-v0")).env
agent = QLearningAgent(alpha=0.5, epsilon=0.25, discount=0.99,
                       get_legal_actions=lambda s: range(env.action_space.n))

rewards = []
for i in range(1000):
    rewards.append(play_and_train(env, agent))
    agent.epsilon *= 0.99
    if i % 100 == 0:
        clear_output(True)
        plt.title('eps = {:.2e}, mean reward = {:.1f}'.format(agent.epsilon, np.mean(rewards[-10:])))
        plt.plot(rewards)
        plt.show()