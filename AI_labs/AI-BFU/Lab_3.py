import sys
import numpy as np

# Импорт внешнего модуля
from mdp import MDP, FrozenLakeEnv, has_graphviz, plot_graph_with_state_values

# 1. Подготовительные действия
transition_probs = {
    's0': {
        'a0': {'s0': 0.5, 's2': 0.5},
        'a1': {'s2': 1}
    },
    's1': {
        'a0': {'s0': 0.7, 's1': 0.1, 's2': 0.2},
        'a1': {'s1': 0.95, 's2': 0.05}
    },
    's2': {
        'a0': {'s0': 0.4, 's2': 0.6},
        'a1': {'s0': 0.3, 's1': 0.3, 's2': 0.4}
    }
}
rewards = {
    's1': {'a0': {'s0': +5}},
    's2': {'a1': {'s0': -1}}
}

mdp = MDP(transition_probs, rewards, initial_state='s0')

# Проверка методов
print("initial state =", mdp.reset())
next_state, reward, done, info = mdp.step('a1')
print("next_state = %s, reward = %s, done = %s" % (next_state, reward, done))

print("mdp.get_all_states =", mdp.get_all_states())
print("mdp.get_possible_actions('s1') = ", mdp.get_possible_actions('s1'))
print("mdp.get_next_states('s1', 'a0') = ", mdp.get_next_states('s1', 'a0'))
print("mdp.get_reward('s1', 'a0', 's0') = ", mdp.get_reward('s1', 'a0', 's0'))
print("mdp.get_transition_prob('s1', 'a0', 's0') = ", mdp.get_transition_prob('s1', 'a0', 's0'))

# 2. Итерации по значениям
def get_action_value(mdp, state_values, state, action, gamma):
    q = 0
    for next_state, prob in mdp.get_next_states(state, action).items():
        reward = mdp.get_reward(state, action, next_state)
        q += prob * (reward + gamma * state_values[next_state])
    return q

def get_new_state_value(mdp, state_values, state, gamma):
    if mdp.is_terminal(state):
        return 0
    actions = mdp.get_possible_actions(state)
    if not actions:
        return 0
    q_values = [get_action_value(mdp, state_values, state, a, gamma) for a in actions]
    return max(q_values)

gamma = 0.9
num_iter = 100
min_difference = 0.001
state_values = {s: 0 for s in mdp.get_all_states()}

if has_graphviz:
    display(plot_graph_with_state_values(mdp, state_values))

for i in range(num_iter):
    new_state_values = {s: get_new_state_value(mdp, state_values, s, gamma) for s in state_values}
    diff = max(abs(new_state_values[s] - state_values[s]) for s in state_values)
    print("iter %4i | diff: %6.5f | " % (i, diff), end="")
    print(" ".join("V(%s) = %.3f" % (s, v) for s, v in state_values.items()))
    state_values = new_state_values
    if diff < min_difference:
        print("Terminated")
        break

if has_graphviz:
    display(plot_graph_with_state_values(mdp, state_values))

print("Final state values:", state_values)

# 3. Оптимальное действие
def get_optimal_action(mdp, state_values, state, gamma=0.9):
    if mdp.is_terminal(state):
        return None
    actions = mdp.get_possible_actions(state)
    q_values = [get_action_value(mdp, state_values, state, a, gamma) for a in actions]
    best_idx = np.argmax(q_values)
    return actions[best_idx]

# Тесты
assert get_optimal_action(mdp, state_values, 's0', gamma) == 'a1'
assert get_optimal_action(mdp, state_values, 's1', gamma) == 'a0'
assert get_optimal_action(mdp, state_values, 's2', gamma) == 'a1'

# 4. Frozen Lake
mdp = FrozenLakeEnv(slip_chance=0)
mdp.render()

def value_iteration(mdp, state_values=None, gamma=0.9, num_iter=1000, min_difference=1e-5):
    if state_values is None:
        state_values = {s: 0 for s in mdp.get_all_states()}
    for i in range(num_iter):
        new_state_values = {s: get_new_state_value(mdp, state_values, s, gamma) for s in state_values}
        diff = max(abs(new_state_values[s] - state_values[s]) for s in state_values)
        print("iter %4i | diff: %6.5f | V(start): %3f " %
              (i, diff, new_state_values[mdp._initial_state]))
        state_values = new_state_values
        if diff < min_difference:
            break
    return state_values

state_values = value_iteration(mdp)

# Демонстрация оптимальной политики
s = mdp.reset()
mdp.render()
for t in range(100):
    a = get_optimal_action(mdp, state_values, s, gamma)
    print(a, end='\n\n')
    s, r, done, _ = mdp.step(a)
    mdp.render()
    if done:
        break