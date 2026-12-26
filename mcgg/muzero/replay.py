from collections import deque
import random

import numpy as np


class ReplayBuffer:
    def __init__(self, capacity: int = 50_000, seed: int = 42):
        self.capacity = capacity
        self._data = deque(maxlen=capacity)
        self._random = random.Random(seed)

    def add(
        self,
        observation: np.ndarray,
        action: int,
        reward: float,
        value_target: float,
        action_mask: np.ndarray,
    ) -> None:
        self._data.append(
            (
                np.asarray(observation, dtype=np.float32).copy(),
                int(action),
                float(reward),
                float(value_target),
                np.asarray(action_mask, dtype=np.int8).copy(),
            )
        )

    def __len__(self) -> int:
        return len(self._data)

    def sample(self, batch_size: int):
        import torch

        if len(self) < batch_size:
            batch_size = len(self)
        if batch_size == 0:
            return None

        rows = self._random.sample(list(self._data), batch_size)
        return (
            torch.from_numpy(np.stack([row[0] for row in rows])).float(),
            torch.tensor([row[1] for row in rows], dtype=torch.long),
            torch.tensor([row[2] for row in rows], dtype=torch.float32),
            torch.tensor([row[3] for row in rows], dtype=torch.float32),
            torch.from_numpy(np.stack([row[4] for row in rows])).float(),
        )
