from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class EmulatorFrame:
    png: bytes
    width: int
    height: int


class EmulatorController(ABC):
    @abstractmethod
    def capture(self) -> EmulatorFrame:
        """Capture a frame without modifying game state."""

    @abstractmethod
    def tap(self, x: int, y: int) -> None:
        """Perform one confirmed emulator tap."""

    @abstractmethod
    def stop(self) -> None:
        """Stop input and return control to the user."""
