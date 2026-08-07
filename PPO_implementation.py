import gymnasium as gym
from stable_baselines3 import PPO

env = gym.make("CartPole-v1")

model = PPO(
    policy = "MlpPolicy",
    env = env,
    learning_rate = 3e-4,
    n_steps = 2048,
    batch_size = 64,
    gamma = 0.99,
    verbose = 1
)

model.learn(total_timesteps = 200000)
model.save("ppo_cartpole")

obs, info = env.reset()

for _ in range(500):
    action , _ = model.predict(obs , deterministic = True)
    obs , reward , terminated , truncated , info = env.step(action)

    done = terminated or truncated

    env.render()

    if done:
        obs , info = env.reset()

env.close()
print("Training completed")