
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from agent import QLearningAgent
from environment import N_ACTIONS, PingPongEnv


def rolling_average(x: list[float], window: int = 50) -> np.ndarray:
    if len(x) < window:
        return np.array(x, dtype=np.float32)
    arr = np.array(x, dtype=np.float32)
    kernel = np.ones(window, dtype=np.float32) / window
    return np.convolve(arr, kernel, mode="valid")


def train(
    episodes: int = 7500,
    max_steps_per_episode: int = 2000,
    save_path: str = "q_table.pkl",
    plot_path: str = "learning_curve.png",
) -> None:
    env = PingPongEnv(render=False, opponent="bot")
    agent = QLearningAgent(
        state_shape=PingPongEnv.state_space_shape(),
        n_actions=N_ACTIONS,
        alpha=0.1,
        gamma=0.95,
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.9995,
    )

    episode_rewards: list[float] = []
    episode_lengths: list[int] = []

    for ep in range(episodes):
        state = env.reset()
        total_reward: float = 0.0
        steps: int = 0

        for _ in range(max_steps_per_episode):
            action = agent.choose_action(state)
            next_state, reward, done, _ = env.step(action)
            agent.learn(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward
            steps += 1
            if done:
                break

        agent.decay_epsilon()
        episode_rewards.append(total_reward)
        episode_lengths.append(steps)

        if (ep + 1) % 100 == 0:
            avg_reward = float(np.mean(episode_rewards[-100:]))
            print(
                f"Ep {ep + 1:>5d} | avg_reward(100)={avg_reward:7.2f} "
                f"| epsilon={agent.epsilon:.3f} | steps={steps}"
            )

    env.close()

    # Save Q-table
    save_full = Path(save_path).resolve()
    agent.save(save_full)
    print(f"Q-table saved -> {save_full}")

    # Plot learning curve
    plt.figure(figsize=(12, 6))
    plt.plot(episode_rewards, alpha=0.3, label="Episode reward", color="steelblue")

    window = 50
    rolling = rolling_average(episode_rewards, window=window)
    x_rolling = np.arange(len(rolling)) + window - 1
    plt.plot(x_rolling, rolling, label=f"Rolling avg ({window})", color="crimson", linewidth=2)

    plt.xlabel("Episodes")
    plt.ylabel("Accumulative Reward")
    plt.title("Q-Learning Ping Pong - Learning Curve")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(plot_path, dpi=120)
    print(f"Learning curve saved -> {Path(plot_path).resolve()}")
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=7500)
    parser.add_argument("--save-path", type=str, default="q_table.pkl")
    parser.add_argument("--plot-path", type=str, default="learning_curve.png")
    args = parser.parse_args()
    train(episodes=args.episodes, save_path=args.save_path, plot_path=args.plot_path)


if __name__ == "__main__":
    main()
