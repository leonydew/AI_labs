import sys
import os
import gym
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import clear_output
from collections import defaultdict

# 1. Инициализация среды
env = gym.make("Taxi-v3")
env.reset()
env.render()

n_states = env.observation_space.n
n_actions = env.action_space.n
print("n_states=%i, n_actions=%i" % (n_states, n_actions))

# 2. Создание стохастической политики
def initialize_policy(n_states, n_actions):
    policy = np.ones((n_states, n_actions)) / n_actions
    return policy

policy = initialize_policy(n_states, n_actions)

# 3. Игра с моделью
def generate_session(env, policy, t_max=10**4):
    states, actions = [], []
    total_reward = 0.
    s = env.reset()
    for t in range(t_max):
        # Выбор действия согласно политике
        probs = policy[s]
        a = np.random.choice(np.arange(n_actions), p=probs)
        new_s, r, done, info = env.step(a)
        states.append(s)
        actions.append(a)
        total_reward += r
        s = new_s
        if done:
            break
    return states, actions, total_reward

# Проверка
s, a, r = generate_session(env, policy)
assert type(s) == type(a) == list
assert len(s) == len(a)
assert type(r) in [float, np.float64]

# Визуализация начального распределения вознаграждения
sample_rewards = [generate_session(env, policy, t_max=1000)[-1] for _ in range(200)]
plt.hist(sample_rewards, bins=20)
plt.title('Initial reward distribution')
plt.show()

# 3. Шаги кросс-энтропийного метода
def select_elites(states_batch, actions_batch, rewards_batch, percentile):
    threshold = np.percentile(rewards_batch, percentile)
    elite_states = []
    elite_actions = []
    for i in range(len(rewards_batch)):
        if rewards_batch[i] >= threshold:
            elite_states.extend(states_batch[i])
            elite_actions.extend(actions_batch[i])
    return elite_states, elite_actions

def get_new_policy(elite_states, elite_actions, n_states, n_actions):
    new_policy = np.zeros([n_states, n_actions])
    # Подсчет частоты действий для каждого состояния
    for state, action in zip(elite_states, elite_actions):
        new_policy[state, action] += 1
    # Нормализация
    for s in range(n_states):
        if new_policy[s].sum() > 0:
            new_policy[s] /= new_policy[s].sum()
        else:
            new_policy[s] = 1.0 / n_actions
    return new_policy

def show_progress(rewards_batch, log, percentile, reward_range=[-990, +10]):
    mean_reward = np.mean(rewards_batch)
    threshold = np.percentile(rewards_batch, percentile)
    log.append([mean_reward, threshold])
    clear_output(True)
    plt.figure(figsize=[8, 4])
    plt.subplot(1, 2, 1)
    plt.plot(list(zip(*log))[0], label='Mean rewards')
    plt.plot(list(zip(*log))[1], label='Reward thresholds')
    plt.legend()
    plt.grid()
    plt.subplot(1, 2, 2)
    plt.hist(rewards_batch, range=reward_range)
    plt.vlines([threshold], [0], [100], label="percentile", color='red')
    plt.legend()
    plt.grid()
    plt.show()
    print("mean reward = %.3f, threshold=%.3f" % (mean_reward, threshold))

# 4. Тренировочный цикл
policy = initialize_policy(n_states, n_actions)
n_sessions = 250
percentile = 50
learning_rate = 0.5
log = []

for i in range(100):
    # Генерация сессий
    sessions = [generate_session(env, policy) for _ in range(n_sessions)]
    states_batch, actions_batch, rewards_batch = zip(*sessions)

    # Выбор элит
    elite_states, elite_actions = select_elites(states_batch, actions_batch, rewards_batch, percentile)

    # Новая политика
    new_policy = get_new_policy(elite_states, elite_actions, n_states, n_actions)
    policy = learning_rate * new_policy + (1 - learning_rate) * policy

    show_progress(rewards_batch, log, percentile)