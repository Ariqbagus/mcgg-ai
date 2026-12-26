from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class Prediction:
    policy_logits: torch.Tensor
    value: torch.Tensor


class MuZeroNetwork(nn.Module):
    def __init__(self, state_size: int, action_size: int, latent_size: int = 128):
        super().__init__()
        self.action_size = action_size
        self.latent_size = latent_size

        self.representation = nn.Sequential(
            nn.Linear(state_size, latent_size),
            nn.LayerNorm(latent_size),
            nn.GELU(),
            nn.Linear(latent_size, latent_size),
        )
        self.dynamics = nn.Sequential(
            nn.Linear(latent_size + action_size, latent_size),
            nn.LayerNorm(latent_size),
            nn.GELU(),
            nn.Linear(latent_size, latent_size),
        )
        self.reward = nn.Sequential(
            nn.Linear(latent_size, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        self.policy = nn.Sequential(
            nn.Linear(latent_size, 128),
            nn.GELU(),
            nn.Linear(128, action_size),
        )
        self.value = nn.Sequential(
            nn.Linear(latent_size, 128),
            nn.GELU(),
            nn.Linear(128, 1),
            nn.Tanh(),
        )

    def initial_inference(self, observation: torch.Tensor) -> tuple[torch.Tensor, Prediction]:
        latent = self.representation(observation)
        return latent, Prediction(self.policy(latent), self.value(latent).squeeze(-1))

    def recurrent_inference(
        self, latent: torch.Tensor, action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, Prediction]:
        action_hot = torch.nn.functional.one_hot(
            action.long(), num_classes=self.action_size
        ).float()
        next_latent = self.dynamics(
            torch.cat((latent, action_hot), dim=-1)
        )
        reward = self.reward(next_latent).squeeze(-1)
        prediction = Prediction(self.policy(next_latent), self.value(next_latent).squeeze(-1))
        return next_latent, reward, prediction
