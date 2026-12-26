import math

import numpy as np
import torch


class MaskedMCTS:
    """Minimal masked MCTS operating on hidden states from MuZeroNetwork."""

    def __init__(self, network, simulations: int = 32, c_puct: float = 1.25):
        self.network = network
        self.simulations = simulations
        self.c_puct = c_puct

    def choose_action(self, observation: np.ndarray, action_mask: np.ndarray) -> int:
        legal = np.flatnonzero(np.asarray(action_mask).reshape(-1) > 0)
        if len(legal) == 0:
            raise RuntimeError("No legal actions in MaskedMCTS")

        observation_tensor = torch.from_numpy(
            np.asarray(observation, dtype=np.float32).reshape(1, -1)
        )

        with torch.no_grad():
            latent, prediction = self.network.initial_inference(observation_tensor)
            policy = torch.softmax(prediction.policy_logits[0], dim=-1).cpu().numpy()

        policy[~np.isin(np.arange(policy.size), legal)] = 0.0
        policy_sum = policy.sum()
        if policy_sum <= 0:
            policy = np.zeros_like(policy)
            policy[legal] = 1.0 / len(legal)
        else:
            policy /= policy_sum

        visits = np.zeros(policy.size, dtype=np.float32)
        values = np.zeros(policy.size, dtype=np.float32)
        latent = latent.detach()

        for _ in range(self.simulations):
            scores = np.full(policy.size, -np.inf)
            for action in legal:
                exploitation = values[action]
                exploration = self.c_puct * policy[action] * math.sqrt(
                    1.0 + visits.sum()
                ) / (1.0 + visits[action])
                scores[action] = exploitation + exploration
            action = int(np.argmax(scores))

            action_tensor = torch.tensor([action], dtype=torch.long)
            with torch.no_grad():
                next_latent, reward, child_prediction = self.network.recurrent_inference(
                    latent, action_tensor
                )
                value = float(child_prediction.value.item()) + float(reward.item())

            visits[action] += 1
            values[action] += (value - values[action]) / visits[action]
            latent = next_latent.detach()

        return int(max(legal, key=lambda action: visits[action]))
