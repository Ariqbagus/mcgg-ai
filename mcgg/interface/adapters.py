import shutil
import subprocess
from pathlib import Path

from PIL import Image

from mcgg.interface.emulator import EmulatorController, EmulatorFrame


class ADBController(EmulatorController):
    def __init__(self, serial: str | None = None):
        if shutil.which("adb") is None:
            raise RuntimeError("adb executable is required")
        self.serial = serial

    def _adb(self, *args: str) -> subprocess.CompletedProcess:
        command = ["adb"]
        if self.serial:
            command += ["-s", self.serial]
        command += list(args)
        return subprocess.run(command, check=True, capture_output=True)

    def capture(self) -> EmulatorFrame:
        result = self._adb("exec-out", "screencap", "-p")
        with Image.open(__import__("io").BytesIO(result.stdout)) as image:
            width, height = image.size
        return EmulatorFrame(png=result.stdout, width=width, height=height)

    def tap(self, x: int, y: int) -> None:
        self._adb("shell", "input", "tap", str(x), str(y))

    def stop(self) -> None:
        return
