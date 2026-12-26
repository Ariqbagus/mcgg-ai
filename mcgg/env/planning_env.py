from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from mcgg.encoding.schema import Action


PASS = 0
LEVEL = 1
REFRESH = 2
BUY = 3
SELL = 4
MOVE = 5
ITEM = 6
GOGO_CARD = 7

BOARD_SIZE = 28
BENCH_SIZE = 9
SHOP_SIZE = 5
ITEM_SIZE = 10
SYNERGY_SIZE = 20
CHAMPION_FEATURES = 6
OPPONENT_SIZE = 7

PASS_INDEX = 0
LEVEL_INDEX = 1
REFRESH_INDEX = 2
BUY_START = 3
SELL_START = 8
MOVE_BENCH_START = 17
MOVE_BOARD_START = MOVE_BENCH_START + BENCH_SIZE * BOARD_SIZE
ITEM_START = MOVE_BOARD_START + BOARD_SIZE * BOARD_SIZE
GOGO_START = ITEM_START + ITEM_SIZE * BOARD_SIZE
ACTION_SIZE = GOGO_START + 3


class MCGGPlanningEnv(gym.Env):
    """Small 8-player-style planning environment for baseline and MuZero development."""

    metadata = {"render_modes": ["ansi"]}

    def __init__(self, seed: int | None = None, max_round: int = 48):
        super().__init__()
        self.max_round = max_round
        self.action_space = spaces.Discrete(ACTION_SIZE)
        state_size = (
            5
            + BOARD_SIZE * CHAMPION_FEATURES
            + BENCH_SIZE * CHAMPION_FEATURES
            + SHOP_SIZE * CHAMPION_FEATURES
            + ITEM_SIZE * CHAMPION_FEATURES
            + SYNERGY_SIZE
            + OPPONENT_SIZE
        )
        self.observation_space = spaces.Dict(
            {
                "observation": spaces.Box(
                    low=-np.inf, high=np.inf, shape=(state_size,), dtype=np.float32
                ),
                "action_mask": spaces.Box(
                    low=0, high=1, shape=(ACTION_SIZE,), dtype=np.int8
                ),
            }
        )
        self._rng = np.random.default_rng(seed)
        self.reset(seed=seed)

    def reset(self, *, seed: int | None = None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        self.gold = 10
        self.health = 100.0
        self.level = 1
        self.exp = 0
        self.round = 1
        self.actions_taken = 0
        self.board = np.zeros((BOARD_SIZE, CHAMPION_FEATURES), dtype=np.float32)
        self.bench = np.zeros((BENCH_SIZE, CHAMPION_FEATURES), dtype=np.float32)
        self.shop = self._random_shop()
        self.items = np.zeros((ITEM_SIZE, CHAMPION_FEATURES), dtype=np.float32)
        self.synergies = np.zeros(SYNERGY_SIZE, dtype=np.float32)
        self.opponents = np.zeros(OPPONENT_SIZE, dtype=np.float32)
        self._opponent_pool = self._rng.integers(0, 100, size=OPPONENT_SIZE)
        return self._payload(), {}

    def _random_shop(self):
        shop = np.zeros((SHOP_SIZE, CHAMPION_FEATURES), dtype=np.float32)
        for i in range(SHOP_SIZE):
            if self._rng.random() < 0.8:
                shop[i, 0] = 1
                shop[i, 1] = self._rng.integers(1, 5)
        return shop

    def action_to_command(self, action: int | np.ndarray | list) -> Action:
        arr = np.asarray(action).reshape(-1)
        if arr.size == 3:
            return Action(int(arr[0]), int(arr[1]), int(arr[2]))

        index = int(arr[0])
        if index == 0:
            return Action(PASS)
        if index == 1:
            return Action(LEVEL)
        if index == 2:
            return Action(REFRESH)
        if 3 <= index <= 7:
            return Action(BUY, index - 3)
        if 8 <= index <= 16:
            return Action(SELL, index - 8)
        if MOVE_BENCH_START <= index < MOVE_BOARD_START:
            offset = index - MOVE_BENCH_START
            source, target = divmod(offset, BOARD_SIZE)
            return Action(MOVE, source, target)
        if MOVE_BOARD_START <= index < ITEM_START:
            offset = index - MOVE_BOARD_START
            source, target = divmod(offset, BOARD_SIZE)
            return Action(MOVE, BENCH_SIZE + source, target)
        if ITEM_START <= index < GOGO_START:
            offset = index - ITEM_START
            item, target = divmod(offset, BOARD_SIZE)
            return Action(ITEM, item, target)
        if GOGO_START <= index < ACTION_SIZE:
            return Action(GOGO_CARD, index - GOGO_START)
        raise ValueError(f"Invalid action index: {index}")

    def decode_action(self, action: int | np.ndarray | list) -> tuple[int, int, int]:
        return self.action_to_command(action).to_tuple()

    def action_mask(self) -> np.ndarray:
        mask = np.zeros(ACTION_SIZE, dtype=np.int8)
        mask[0] = 1

        if self.gold >= 4 and self.level < 9:
            mask[1] = 1
        if self.gold >= 2:
            mask[2] = 1

        for i in range(SHOP_SIZE):
            if self.shop[i, 0] and self.gold >= 1:
                mask[3 + i] = 1

        for i in range(BENCH_SIZE):
            if np.any(self.bench[i]):
                mask[8 + i] = 1

        for source in range(BENCH_SIZE):
            if np.any(self.bench[source]):
                for target in range(BOARD_SIZE):
                    if not np.any(self.board[target]):
                        mask[17 + source * BOARD_SIZE + target] = 1

        for source in range(BOARD_SIZE):
            if np.any(self.board[source]):
                for target in range(BOARD_SIZE):
                    if source != target and not np.any(self.board[target]):
                        mask[MOVE_BOARD_START + source * BOARD_SIZE + target] = 1

        for item in range(ITEM_SIZE):
            if np.any(self.items[item]):
                for target in range(BOARD_SIZE):
                    if np.any(self.board[target]):
                        mask[ITEM_START + item * BOARD_SIZE + target] = 1

        if self.round % 5 == 0:
            mask[GOGO_START:GOGO_START + 3] = 1
        return mask

    def _payload(self):
        scalars = np.asarray(
            [self.gold, self.health, self.level, self.exp, self.round],
            dtype=np.float32,
        )
        observation = np.concatenate(
            (
                scalars,
                self.board.reshape(-1),
                self.bench.reshape(-1),
                self.shop.reshape(-1),
                self.items.reshape(-1),
                self.synergies,
                self.opponents,
            )
        ).astype(np.float32)
        return {
            "observation": observation,
            "action_mask": self.action_mask(),
        }

    def step(self, action):
        command = self.action_to_command(action)
        action_index = int(np.asarray(action).reshape(-1)[0]) if np.asarray(action).size == 1 else None
        legal = self.action_mask()
        if action_index is not None and legal[action_index] == 0:
            return self._payload(), -0.5, False, True, {"invalid_action": True}

        reward = 0.0

        if command.type == PASS:
            reward -= 0.01
        elif command.type == LEVEL:
            self.gold -= 4
            self.exp += 4
            if self.exp >= self.level * 2:
                self.exp = 0
                self.level = min(9, self.level + 1)
                reward += 0.05
        elif command.type == REFRESH:
            self.gold -= 2
            self.shop = self._random_shop()
        elif command.type == BUY:
            slot = command.source
            if np.any(self.shop[slot]):
                empty = np.flatnonzero(~np.any(self.bench, axis=1))
                if empty.size:
                    self.bench[empty[0]] = self.shop[slot].copy()
                    self.gold -= max(1, int(self.shop[slot, 1]))
                    self.shop[slot] = 0
                    reward += 0.02
        elif command.type == SELL:
            slot = command.source
            if np.any(self.bench[slot]):
                self.gold += 1
                self.bench[slot] = 0
        elif command.type == MOVE:
            source = command.source
            target = command.target
            if source < BENCH_SIZE:
                if np.any(self.bench[source]) and not np.any(self.board[target]):
                    self.board[target] = self.bench[source].copy()
                    self.bench[source] = 0
            else:
                source -= BENCH_SIZE
                if np.any(self.board[source]) and not np.any(self.board[target]):
                    self.board[target] = self.board[source].copy()
                    self.board[source] = 0
        elif command.type == ITEM:
            item = command.source
            target = command.target
            if np.any(self.items[item]) and np.any(self.board[target]):
                self.items[item] = 0
                reward += 0.03
        elif command.type == GOGO_CARD:
            reward += 0.02

        self.actions_taken += 1
        if self.actions_taken >= 15:
            self.actions_taken = 0
            reward += self._resolve_round()
            self.round += 1
            self.gold = min(100, self.gold + 5)
            self.shop = self._random_shop()

        terminated = self.health <= 0 or self.round > self.max_round
        truncated = False
        if terminated:
            reward += 40.0 * (1.0 - self.round / (self.max_round + 1))
        return self._payload(), float(reward), terminated, truncated, {
            "round": self.round,
            "health": self.health,
            "invalid_action": False,
        }

    def _resolve_round(self):
        board_power = float(np.count_nonzero(self.board))
        opponent_power = float(self._rng.integers(1, max(2, BOARD_SIZE)))
        damage = max(0.0, opponent_power - board_power)
        if damage > board_power:
            self.health -= min(30.0, damage)
            return -float(damage) * 0.01
        return 0.02

    def render(self):
        return (
            f"round={self.round} health={self.health:.1f} gold={self.gold} "
            f"level={self.level} board={np.count_nonzero(self.board)}"
        )
