
from __future__ import annotations
import random
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pygame


# ---------- Configuration ----------
SCREEN_WIDTH: int = 600
SCREEN_HEIGHT: int = 400

PADDLE_WIDTH: int = 10
PADDLE_HEIGHT: int = 70
PADDLE_SPEED: int = 6

BALL_SIZE: int = 10
BALL_SPEED_X: int = 5
BALL_SPEED_Y: int = 4

# State discretization bins
X_BINS: int = 12
Y_BINS: int = 12
PADDLE_BINS: int = 12

# Actions
ACTION_UP: int = 0
ACTION_DOWN: int = 1
ACTION_STAY: int = 2
N_ACTIONS: int = 3

# Colors
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
GREEN = (0, 200, 0)
RED = (200, 0, 0)


@dataclass
class BallState:
    x: float
    y: float
    vx: float
    vy: float   


class PingPongEnv:

    def __init__(self, render: bool = False, opponent: str = "bot") -> None:
        self.render_mode: bool = render
        self.opponent: str = opponent  # "bot" | "human" | "wall"
        self.screen: Optional[pygame.Surface] = None
        self.clock: Optional[pygame.time.Clock] = None
        self.font: Optional[pygame.font.Font] = None

        if self.render_mode:
            pygame.init()
            self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
            pygame.display.set_caption("Ping Pong Q-Learning")
            self.clock = pygame.time.Clock()
            self.font = pygame.font.SysFont("Arial", 20)

        # Scores
        self.ai_score: int = 0
        self.opp_score: int = 0

        # Entities
        self.ai_paddle_y: float = 0.0
        self.opp_paddle_y: float = 0.0
        self.ball: BallState = BallState(0, 0, 0, 0)

        self.reset()

    # ---------- Core API ----------
    def reset(self) -> tuple:
        """Reset ball and paddles. Returns discretized state."""
        self.ai_paddle_y = (SCREEN_HEIGHT - PADDLE_HEIGHT) / 2
        self.opp_paddle_y = (SCREEN_HEIGHT - PADDLE_HEIGHT) / 2

        self.ball = BallState(
            x=SCREEN_WIDTH / 2,
            y=SCREEN_HEIGHT / 2,
            vx=BALL_SPEED_X * random.choice([-1, 1]),
            vy=BALL_SPEED_Y * random.choice([-1, 1]),
        )
        return self._get_state()

    def step(self, action: int, opponent_action: Optional[int] = None) -> tuple:
        # 1. Move AI paddle
        self._move_paddle(action, is_ai=True)
        # 2. Move opponent paddle
        if self.opponent == "human" and opponent_action is not None:
            self._move_paddle(opponent_action, is_ai=False)
        elif self.opponent == "bot":
            self._move_bot_paddle()
        # 3. Move ball
        self.ball.x += self.ball.vx
        self.ball.y += self.ball.vy

        # 4. Top/Bottom wall collisions
        if self.ball.y <= 0:
            self.ball.y = 0
            self.ball.vy *= -1
        elif self.ball.y >= SCREEN_HEIGHT - BALL_SIZE:
            self.ball.y = SCREEN_HEIGHT - BALL_SIZE
            self.ball.vy *= -1

        reward: float = 0.0
        done: bool = False

        # 5. Paddle collisions and scoring
        # AI (left) paddle
        if self.ball.x <= PADDLE_WIDTH:
            if self.ai_paddle_y <= self.ball.y + BALL_SIZE and \
               self.ball.y <= self.ai_paddle_y + PADDLE_HEIGHT:
                # Hit!
                self.ball.x = PADDLE_WIDTH
                self.ball.vx *= -1
                reward += 10.0
            elif self.ball.x < 0:
                # Missed - opponent scores
                reward -= 10.0  
                self.opp_score += 1
                done = True

        # Opponent (right) paddle
        if self.ball.x >= SCREEN_WIDTH - PADDLE_WIDTH - BALL_SIZE:
            if self.opp_paddle_y <= self.ball.y + BALL_SIZE and \
               self.ball.y <= self.opp_paddle_y + PADDLE_HEIGHT:
                self.ball.x = SCREEN_WIDTH - PADDLE_WIDTH - BALL_SIZE
                self.ball.vx *= -1
            elif self.ball.x > SCREEN_WIDTH:
                # AI scores
                self.ai_score += 1
                done = True

        # 6. Shaping reward: +1 if paddle moves closer to ball's Y
        paddle_center = self.ai_paddle_y + PADDLE_HEIGHT / 2
        dist = abs(paddle_center - (self.ball.y + BALL_SIZE / 2))
        if dist < PADDLE_HEIGHT / 2:
            reward += 0.1  # small positive for tracking

        return self._get_state(), reward, done, {"ai_score": self.ai_score, "opp_score": self.opp_score}

    def render(self) -> None:
        """Draw current frame."""
        if not self.render_mode or self.screen is None:
            return
        self.screen.fill(BLACK)
        # Paddles
        pygame.draw.rect(self.screen, GREEN, (0, int(self.ai_paddle_y), PADDLE_WIDTH, PADDLE_HEIGHT))
        pygame.draw.rect(
            self.screen, RED,
            (SCREEN_WIDTH - PADDLE_WIDTH, int(self.opp_paddle_y), PADDLE_WIDTH, PADDLE_HEIGHT),
        )
        # Ball
        pygame.draw.rect(
            self.screen, WHITE,
            (int(self.ball.x), int(self.ball.y), BALL_SIZE, BALL_SIZE),
        )
        # Middle line
        for y in range(0, SCREEN_HEIGHT, 20):
            pygame.draw.rect(self.screen, WHITE, (SCREEN_WIDTH // 2 - 1, y, 2, 10))
        # Score
        if self.font is not None:
            score_text = self.font.render(f"AI {self.ai_score}   {self.opp_score} Human", True, WHITE)
            self.screen.blit(score_text, (SCREEN_WIDTH // 2 - 80, 10))
        pygame.display.flip()

    def close(self) -> None:
        if self.render_mode:
            pygame.quit()

    # ---------- Helpers ----------
    def _move_paddle(self, action: int, is_ai: bool) -> None:
        paddle_y = self.ai_paddle_y if is_ai else self.opp_paddle_y
        if action == ACTION_UP:
            paddle_y -= PADDLE_SPEED
        elif action == ACTION_DOWN:
            paddle_y += PADDLE_SPEED
        # Clamp
        paddle_y = max(0.0, min(SCREEN_HEIGHT - PADDLE_HEIGHT, paddle_y))
        if is_ai:
            self.ai_paddle_y = paddle_y
        else:
            self.opp_paddle_y = paddle_y

    def _move_bot_paddle(self) -> None:
        """Simple tracking bot for training opponent."""
        paddle_center = self.opp_paddle_y + PADDLE_HEIGHT / 2
        ball_center = self.ball.y + BALL_SIZE / 2
        # Add some imperfection so AI actually gets turns
        if paddle_center < ball_center - 8:
            self.opp_paddle_y += PADDLE_SPEED * 0.75
        elif paddle_center > ball_center + 8:
            self.opp_paddle_y -= PADDLE_SPEED * 0.75
        self.opp_paddle_y = max(0.0, min(SCREEN_HEIGHT - PADDLE_HEIGHT, self.opp_paddle_y))

    def _get_state(self) -> tuple[int, int, int, int, int]:
        """Discretize continuous coordinates into bins."""
        bx = int(np.clip(self.ball.x / SCREEN_WIDTH * X_BINS, 0, X_BINS - 1))
        by = int(np.clip(self.ball.y / SCREEN_HEIGHT * Y_BINS, 0, Y_BINS - 1))
        vx_dir = 0 if self.ball.vx < 0 else 1
        vy_dir = 0 if self.ball.vy < 0 else 1
        py = int(np.clip(self.ai_paddle_y / (SCREEN_HEIGHT - PADDLE_HEIGHT) * PADDLE_BINS, 0, PADDLE_BINS - 1))
        return (bx, by, vx_dir, vy_dir, py)

    @staticmethod
    def state_space_shape() -> tuple[int, int, int, int, int]:
        return (X_BINS, Y_BINS, 2, 2, PADDLE_BINS)
