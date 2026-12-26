import numpy as np

from mcgg import MCGGPlanningEnv
from mcgg.baselines.random_policy import random_policy


def test_reset_and_deterministic_seed():
    env = MCGGPlanningEnv(seed=7)
    first, _ = env.reset(seed=7)
    env = MCGGPlanningEnv(seed=7)
    second, _ = env.reset(seed=7)
    assert np.array_equal(first["observation"], second["observation"])
    assert np.array_equal(first["action_mask"], second["action_mask"])


def test_legal_random_episode():
    env = MCGGPlanningEnv(seed=123, max_round=6)
    observation, _ = env.reset(seed=123)
    for _ in range(500):
        action = random_policy(observation)
        assert observation["action_mask"][action] == 1
        observation, reward, terminated, truncated, info = env.step(action)
        assert np.isfinite(reward)
        assert not info.get("invalid_action")
        if terminated or truncated:
            break
    else:
        raise AssertionError("Episode did not terminate")


def test_action_encoding():
    env = MCGGPlanningEnv(seed=1)
    assert env.decode_action([0, 0, 0]) == (0, 0, 0)
    assert env.decode_action([1, 0, 0]) == (1, 0, 0)
