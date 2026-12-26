import numpy as np


def random_policy(observation):
    mask = np.asarray(observation["action_mask"])
    legal = np.flatnonzero(mask > 0)
    return int(np.random.choice(legal))
