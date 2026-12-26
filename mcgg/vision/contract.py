from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mcgg.encoding.schema import MCGGObservation


@dataclass(frozen=True)
class VisionResult:
    observation: MCGGObservation
    confidence: float
    state: str
    raw: dict


class ScreenParser(ABC):
    @abstractmethod
    def parse(self, frame: np.ndarray) -> VisionResult:
        """Convert one emulator frame into a versioned MCGG observation."""


@dataclass
class Calibration:
    emulator_width: int
    emulator_height: int
    layout_version: str

    def save(self, path: str | Path) -> None:
        import json

        Path(path).write_text(
            json.dumps(
                {
                    "emulator_width": self.emulator_width,
                    "emulator_height": self.emulator_height,
                    "layout_version": self.layout_version,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "Calibration":
        import json

        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**data)
