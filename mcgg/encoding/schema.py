from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class MCGGObservation:
    gold: float
    health: float
    level: int
    exp: int
    round: int
    board: np.ndarray
    bench: np.ndarray
    shop: np.ndarray
    items: np.ndarray
    synergies: np.ndarray
    opponents: np.ndarray

    def to_vector(self) -> np.ndarray:
        vectors = [
            np.asarray([self.gold, self.health, self.level, self.exp, self.round], dtype=np.float32),
            np.asarray(self.board, dtype=np.float32).reshape(-1),
            np.asarray(self.bench, dtype=np.float32).reshape(-1),
            np.asarray(self.shop, dtype=np.float32).reshape(-1),
            np.asarray(self.items, dtype=np.float32).reshape(-1),
            np.asarray(self.synergies, dtype=np.float32).reshape(-1),
            np.asarray(self.opponents, dtype=np.float32).reshape(-1),
        ]
        return np.concatenate(vectors)


@dataclass(frozen=True)
class Action:
    type: int
    source: int = 0
    target: int = 0

    def to_tuple(self) -> tuple[int, int, int]:
        return (self.type, self.source, self.target)
