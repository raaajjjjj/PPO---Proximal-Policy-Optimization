# PPO & Deep Q-Network (PyTorch + Gymnasium)

Clean implementations of **Proximal Policy Optimization (PPO-Clip)** from scratch in PyTorch and a **CNN-based Deep Q-Network (DQN)** with experience replay and fixed target-network updates, alongside a `Stable-Baselines3` baseline.

## Repository Contents

- `ppo_scratch.py` — Pure PyTorch PPO-Clip implementation (`ActorCritic` MLP, orthogonal init, rollout buffer, Generalized Advantage Estimation `GAE(λ)`, clipped surrogate objective, value loss, entropy bonus, and deterministic policy evaluation).
- `dqn_cnn.py` — Pure PyTorch Nature-style `AtariCNNQNetwork` (`(4, 84, 84)` stacked frames), `ReplayBuffer`, and `DQNAgent` with periodic hard target-network synchronization and Huber loss.
- `PPO_implementation.py` — Baseline `Stable-Baselines3` PPO training script on `CartPole-v1` (`ppo_cartpole.zip`).
- `tests/test_rl.py` — Unit tests verifying GAE masking/discounting, actor-critic tensor shapes, CNN-DQN forward pass, replay sampling, and fixed target-network synchronization.

## Verified Results (`CartPole-v1`)

Running `ppo_scratch.py` for `81,920` steps (`seed=42`) reaches the maximum episode return:

```text
update= 20/80 steps= 20480 train_rew_10= 177.1 approx_kl=0.0053 clipfrac=0.012 v_loss=43.260
update= 40/80 steps= 40960 train_rew_10= 465.3 approx_kl=0.0006 clipfrac=0.000 v_loss=13.343
update= 60/80 steps= 61440 train_rew_10= 337.6 approx_kl=0.0005 clipfrac=0.000 v_loss=25.992
update= 80/80 steps= 81920 train_rew_10= 500.0 approx_kl=0.0005 clipfrac=0.000 v_loss=57.726
Eval (20 deterministic episodes): mean=500.0 +/- 0.0 [500.0, 500.0]
```

## Baseline Telemetry & `explained_variance` Observation

From the `Stable-Baselines3` `CartPole-v1` run (`image-2.png`, `image-3.png`):

![PPO training curves](image-2.png)
![PPO evaluation curves](image-3.png)

- `approx_kl`: `0.008 -> 0.001` (policy updates stay within the trust region)
- `clip_fraction`: `0.09 -> 0.035` (fewer ratio clips after convergence)
- `entropy_loss`: `-0.687 -> -0.243` (policy becomes deterministic as it solves the task)
- `value_loss`: `52 -> 3.06e-7`
- `ep_rew_mean`: `26 -> 500`

> **Diagnostic note (`explained_variance`):** Near convergence, `explained_variance` dropped from `-0.007` to `-1.09` even as `value_loss` approached zero. Because returns saturate at `500` with near-zero target variance ($\mathrm{Var}(y) \to 0$), the `1 - Var(y - \hat{y}) / Var(y)` ratio amplifies tiny residual errors—a metric degeneracy at convergence rather than critic failure.

## Running & Testing

```bash
python -m unittest discover -s tests -v
python ppo_scratch.py --env CartPole-v1 --timesteps 81920 --seed 42
```
