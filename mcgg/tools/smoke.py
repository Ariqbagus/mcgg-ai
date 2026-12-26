from mcgg import MCGGPlanningEnv
from mcgg.baselines.random_policy import random_policy


def main():
    env = MCGGPlanningEnv(seed=42)
    observation, _ = env.reset(seed=42)
    total_reward = 0.0

    for _ in range(200):
        action = random_policy(observation)
        observation, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        if terminated or truncated:
            break

    print(env.render())
    print("total_reward=", round(total_reward, 3), "info=", info)


if __name__ == "__main__":
    main()
