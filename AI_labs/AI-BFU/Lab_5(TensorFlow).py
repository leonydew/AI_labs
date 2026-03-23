import gym
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
import keras.layers as L

env = gym.make("CartPole-v0").env
env.reset()
n_actions = env.action_space.n
state_dim = env.observation_space.shape[0]

# Создание сети
network = keras.models.Sequential()
network.add(L.InputLayer(state_dim))
network.add(L.Dense(64, activation='relu'))
network.add(L.Dense(64, activation='relu'))
network.add(L.Dense(n_actions, activation='linear'))

def get_action(state, epsilon=0):
    if np.random.random() < epsilon:
        return np.random.randint(n_actions)
    else:
        q_values = network.predict(state[np.newaxis])[0]
        return int(np.argmax(q_values))

# Плейсхолдеры и target
states_ph = tf.keras.backend.placeholder(dtype='float32', shape=(None, state_dim))
actions_ph = tf.keras.backend.placeholder(dtype='int32', shape=[None])
rewards_ph = tf.keras.backend.placeholder(dtype='float32', shape=[None])
next_states_ph = tf.keras.backend.placeholder(dtype='float32', shape=(None, state_dim))
is_done_ph = tf.keras.backend.placeholder(dtype='bool', shape=[None])

predicted_qvalues = network(states_ph)
predicted_qvalues_for_actions = tf.reduce_sum(predicted_qvalues * tf.one_hot(actions_ph, n_actions), axis=1)

gamma = 0.99
predicted_next_qvalues = network(next_states_ph)
next_state_values = tf.reduce_max(predicted_next_qvalues, axis=1)
target_qvalues_for_actions = rewards_ph + gamma * next_state_values
target_qvalues_for_actions = tf.where(is_done_ph, rewards_ph, target_qvalues_for_actions)

loss = tf.reduce_mean((predicted_qvalues_for_actions - tf.stop_gradient(target_qvalues_for_actions)) ** 2)
train_step = tf.train.AdamOptimizer(1e-4).minimize(loss)

sess = tf.Session()
sess.run(tf.global_variables_initializer())

def generate_session(env, t_max=1000, epsilon=0, train=False):
    total_reward = 0
    s = env.reset()
    for t in range(t_max):
        a = get_action(s, epsilon=epsilon)
        next_s, r, done, _ = env.step(a)
        if train:
            sess.run(train_step, {
                states_ph: [s],
                actions_ph: [a],
                rewards_ph: [r],
                next_states_ph: [next_s],
                is_done_ph: [done]
            })
        total_reward += r
        s = next_s
        if done:
            break
    return total_reward

epsilon = 0.5
for i in range(1000):
    session_rewards = [generate_session(env, epsilon=epsilon, train=True) for _ in range(100)]
    print("epoch #{} mean reward = {:.3f}, epsilon = {:.3f}".format(i, np.mean(session_rewards), epsilon))
    epsilon *= 0.99
    if np.mean(session_rewards) > 300:
        print("You Win!")
        break