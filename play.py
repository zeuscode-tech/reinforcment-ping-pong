
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pygame

from agent import QLearningAgent
from environment import (
    ACTION_DOWN,
    ACTION_STAY,
    ACTION_UP,
    PingPongEnv,
)


def get_human_action() -> int:
    keys = pygame.key.get_pressed()
    if keys[pygame.K_UP]:
        return ACTION_UP
    if keys[pygame.K_DOWN]:
        return ACTION_DOWN
    return ACTION_STAY


def play(q_table_path: str = "q_table.pkl", fps: int = 60) -> None:
    path = Path(q_table_path)
    if not path.exists():
        print(f"ERROR: Q-table not found at {path.resolve()}. Run train.py first.")
        sys.exit(1)

    agent = QLearningAgent.load(path)
    agent.epsilon = 0.0  # pure greedy

    env = PingPongEnv(render=True, opponent="human")
    state = env.reset()

    clock = pygame.time.Clock()
    running: bool = True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                running = False

        # AI plays greedily
        ai_action: int = agent.choose_action(state, greedy=True)
        # Human controls right paddle
        human_action: int = get_human_action()

        state, _reward, done, info = env.step(ai_action, opponent_action=human_action)
        env.render()

        if done:
            # Brief pause then reset for next point
            pygame.time.wait(600)
            state = env.reset()

        clock.tick(fps)

    env.close()
    print(f"Final score — AI: {env.ai_score}  |  Human: {env.opp_score}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--q-table", type=str, default="q_table.pkl")
    parser.add_argument("--fps", type=int, default=60)
    args = parser.parse_args()
    play(q_table_path=args.q_table, fps=args.fps)


if __name__ == "__main__":
    main()
