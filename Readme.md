## Implemented PPO - Proximal Policy Optimization from scratch

# It includes:
    Policy network(actor)
    Value network(critic) or a shared actor-critic architecture
    Trajectory collection
    Advantage estimation or GAE
    Computatio of returns 
    Probability ratio 
    ![](image.png)
    Clipped surrgoate Obj
    ![](image-1.png)
    Value loss
    Entropy bonus
    Gradient updates over multiple epochs
    Synchronizing the old and new policies after each update


### Observations achieved from a healthy PPO training run on CartPole

![alt text](image-2.png)
---
![alt text](image-3.png)

```
approx_kl: 0.008 → 0.001 
KL divergence dropped — new policy is staying close to old policy. PPO clipping is working correctly. Stable updates.

clip_fraction: 0.09 → 0.035 
Fewer updates being clipped — agent is making smaller, more confident steps. Training converged.

entropy_loss: -0.687 → -0.243 
Entropy increased (less negative) — agent is becoming more decisive, less random. Makes sense as it learns.

value_loss: 52 → 0.000000306 
Critic learned to predict returns accurately. Massive improvement.

ep_rew_mean: 26 → 500 
This is the most important one. Episode reward went from 26 to 500 — CartPole's maximum. Your agent solved the environment.
```

---

### One Important Obs:
    [explained_variance]
        - went from -0.007 to -1.09
    Got worse, not better

    # For explained_variance - 1 indicates the critic explains almost all the variance in the return, 0 means its no better than predicting a constant , and negative means its worse than that baseline

    # And for the record -  When value_loss is near zero, returns are nearly constant (agent always gets 500), so explained_variance becomes unstable because there's almost no variance left to explain. The metric breaks down at convergence, not the model.

## Key Concepts :

### Clipped surrogate objective
    # Constrains policy updates by limiting the probability ratio, preventing unstable large updates during training.

### Actor-Critic architecture
    # Where the actor learns the policy while the critic estimates state values to reduce the variance of policy gradients.

## How to run
```
pip install stable-baselines3 gymnasium
python ppo_cartpole.py
```