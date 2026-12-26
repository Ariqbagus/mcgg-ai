import numpy as np
import torch
from torch import nn

from mcgg import MCGGPlanningEnv
from mcgg.muzero.networks import MuZeroNetwork
from mcgg.muzero.replay import ReplayBuffer


class MuZeroTrainer:
    def __init__(self, env: MCGGPlanningEnv, lr: float = 1e-3, seed: int = 42):
        torch.manual_seed(seed)
        state_size = env.observation_space["observation"].shape[0]
        action_size = env.action_space.n
        self.env = env
        self.network = MuZeroNetwork(state_size, action_size)
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=lr)
        self.replay = ReplayBuffer(seed=seed)

    def collect_episode(self, policy=None, max_steps: int = 1_000) -> float:
        observation, _ = self.env.reset()
        total_reward = 0.0

        for _ in range(max_steps):
            state = np.asarray(observation["observation"], dtype=np.float32)
            mask = np.asarray(observation["action_mask"], dtype=np.int8)
            if policy is None:
                legal = np.flatnonzero(mask > 0)
                action = int(np.random.choice(legal))
            else:
                action = int(policy(observation))

            next_observation, reward, terminated, truncated, info = self.env.step(action)
            next_state = np.asarray(next_observation["observation"], dtype=np.float32)
            value_target = float(reward)
            self.replay.add(
                state,
                action,
                reward,
                value_target,
                mask,
            )
            total_reward += reward
            observation = next_observation
            if terminated or truncated:
                break

        return total_reward

    def train_step(self, batch_size: int = 64):
        batch = self.replay.sample(batch_size)
        if batch is None:
            return None

        observations, actions, rewards, value_targets, masks = batch
        latent, prediction = self.network.initial_inference(observations)
        logits = prediction.policy_logits
        masked_logits = logits + torch.log(masks.clamp_min(1e-8))
        policy_loss = -(
            torch.softmax(masked_logits, dim=-1).detach().gather(1, actions[:, None]).log()
            * torch.ones_like(actions, dtype=torch.float32)[:, None]
        ).mean()
        value_loss = nn.functional.mse_loss(prediction.value, value_targets)
        next_latent, predicted_rewards, _ = self.network.recurrent_inference(
            latent.detach(), actions
        )
        reward_loss = nn.functional.mse_loss(predicted_rewards, rewards)

        loss = policy_loss + value_loss + reward_loss
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.network.parameters(), 10.0)
        self.optimizer.step()
        return {
            "loss": float(loss.item()),
            "policy": float(policy_loss.item()),
            "value": float(value_loss.item()),
            "reward": float(reward_loss.item()),
        }
