import numpy as np
import pytest

from mcgg.muzero.replay import ReplayBuffer


def test_replay_buffer_capacity_and_sample():
    torch = pytest.importorskip("torch")
    assert torch is not None
    replay = ReplayBuffer(capacity=3, seed=42)
    for i in range(5):
        replay.add(
            np.full(10, i, dtype=np.float32),
            i,
            float(i),
            float(i),
            np.ones(20, dtype=np.int8),
        )
    assert len(replay) == 3
    batch = replay.sample(2)
    assert batch is not None
