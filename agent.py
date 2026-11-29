import random

import numpy as np


class QLearningAgent:
    def __init__(
        self,
        grid_size=6,
        num_layouts=3,
        num_actions=6,
        learning_rate=0.1,
        discount_factor=0.95,
        epsilon=1.0,
        epsilon_decay=0.9998,
        min_epsilon=0.05,
    ):
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon
        self.num_actions = num_actions

        # State:
        # (layout ID, robot row, robot column,
        #  current goal row, current goal column,
        #  carrying package)
        self.q_table = np.zeros(
            (
                num_layouts,
                grid_size,
                grid_size,
                grid_size,
                grid_size,
                2,
                num_actions,
            )
        )

    def choose_action(self, state):
        if random.random() < self.epsilon:
            return random.randint(0, self.num_actions - 1)

        q_values = self.q_table[state]
        best_actions = np.flatnonzero(
            q_values == np.max(q_values)
        )

        return int(random.choice(best_actions))

    def learn(self, state, action, reward, next_state, done):
        current_q = self.q_table[state + (action,)]
        best_next_q = np.max(self.q_table[next_state])

        target = reward if done else (
            reward + self.discount_factor * best_next_q
        )

        self.q_table[state + (action,)] += (
            self.learning_rate * (target - current_q)
        )

    def decay_epsilon(self):
        self.epsilon = max(
            self.min_epsilon,
            self.epsilon * self.epsilon_decay,
        )