
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np


class QLearningAgent:
    def __init__(
        self,
        state_shape: tuple[int, ...],
        n_actions: int,
        alpha: float = 0.1,
        gamma: float = 0.95,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.9995,
    ) -> None:
        self.state_shape: tuple[int, ...] = state_shape
        self.n_actions: int = n_actions
        self.alpha: float = alpha              # learning rate
        self.gamma: float = gamma           # discount factor
        self.epsilon: float = epsilon       # exploration rate
        self.epsilon_min: float = epsilon_min
        self.epsilon_decay: float = epsilon_decay

        # Q-table: shape = state_dims + (n_actions,)
        # e.g. (12, 12, 2, 2, 12, 3)
        self.q_table: np.ndarray = np.zeros(state_shape + (n_actions,), dtype=np.float32)

    def choose_action(
        self, state: tuple[int, ...], greedy: bool = False
        ) -> int:
        if not greedy and np.random.random() < self.epsilon:
            return int(np.random.randint(self.n_actions))
        q_values = self.q_table[state]
        max_q = np.max(q_values)
        best_actions = np.flatnonzero(q_values == max_q)
        return int(np.random.choice(best_actions))

    def learn(
        self,
        state: tuple[int, ...],
        action: int,
        reward: float,
        next_state: tuple[int, ...],
        done: bool,
    ) -> None:
        current_q: float = float(self.q_table[state + (action,)])
        if done:
            target: float = reward
        else:
            next_max_q: float = float(np.max(self.q_table[next_state]))
            target = reward + self.gamma * next_max_q
        td_error: float = target - current_q
        self.q_table[state + (action,)] = current_q + self.alpha * td_error

    def decay_epsilon(self) -> None:
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, path: str | Path) -> None:
        data: dict[str, Any] = {
            "q_table": self.q_table,
            "state_shape": self.state_shape,
            "n_actions": self.n_actions,
            "epsilon": self.epsilon,
            "alpha": self.alpha,
            "gamma": self.gamma,
        }
        with open(path, "wb") as f:
            pickle.dump(data, f)

    @classmethod
    def load(cls, path: str | Path) -> "QLearningAgent":
        with open(path, "rb") as f:
            data: dict[str, Any] = pickle.load(f)
        agent = cls(
            state_shape=data["state_shape"],
            n_actions=data["n_actions"],
            alpha=data.get("alpha", 0.1),
            gamma=data.get("gamma", 0.95),
            epsilon=data.get("epsilon", 0.0),
        )
        agent.q_table = data["q_table"]
        return agent
