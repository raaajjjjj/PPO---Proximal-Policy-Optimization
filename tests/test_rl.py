import random
import unittest

import numpy as np
import torch

from dqn_cnn import AtariCNNQNetwork, DQNAgent, DQNConfig, ReplayBuffer
from ppo_scratch import ActorCritic, compute_gae


class TestRLComponents(unittest.TestCase):
    def test_gae_matches_manual_two_step_discount(self) -> None:
        rewards = torch.tensor([1.0, 2.0])
        dones = torch.tensor([0.0, 1.0])
        values = torch.tensor([0.5, 1.0])
        next_val = torch.tensor(99.0)  # Must be masked by done=1.0
        adv, ret = compute_gae(rewards, dones, values, next_val, gamma=0.99, gae_lambda=0.95)
        expected_adv1 = 2.0 - 1.0
        expected_adv0 = (1.0 + 0.99 * 1.0 - 0.5) + 0.99 * 0.95 * expected_adv1
        self.assertAlmostEqual(float(adv[1]), expected_adv1, places=5)
        self.assertAlmostEqual(float(adv[0]), expected_adv0, places=5)
        self.assertTrue(torch.allclose(ret, adv + values))

    def test_actor_critic_shapes(self) -> None:
        net = ActorCritic(obs_dim=4, act_dim=2)
        obs = torch.zeros((8, 4))
        act, logp, ent, val = net.get_action_and_value(obs)
        self.assertEqual(act.shape, (8,))
        self.assertEqual(logp.shape, (8,))
        self.assertEqual(ent.shape, (8,))
        self.assertEqual(val.shape, (8,))

    def test_cnn_dqn_forward_and_target_sync(self) -> None:
        cfg = DQNConfig(in_channels=4, num_actions=6, target_update_interval=2)
        agent = DQNAgent(cfg)
        replay = ReplayBuffer(capacity=16, obs_shape=(4, 84, 84), seed=7)
        rng = np.random.default_rng(7)
        for i in range(8):
            obs = rng.integers(0, 256, size=(4, 84, 84), dtype=np.uint8)
            next_obs = rng.integers(0, 256, size=(4, 84, 84), dtype=np.uint8)
            replay.add(obs, i % 6, 1.0, next_obs, done=(i == 7))

        before_target = [p.clone() for p in agent.target_net.parameters()]
        loss1 = agent.update(replay, batch_size=4)
        self.assertGreater(loss1, 0.0)
        # Target stays frozen on step 1
        for p_before, p_now in zip(before_target, agent.target_net.parameters()):
            self.assertTrue(torch.equal(p_before, p_now))

        # Step 2 triggers sync_target()
        agent.update(replay, batch_size=4)
        for p_on, p_tg in zip(agent.online_net.parameters(), agent.target_net.parameters()):
            self.assertTrue(torch.equal(p_on, p_tg))

        act = agent.select_action(np.zeros((4, 84, 84), dtype=np.uint8), epsilon=0.0, rng=random.Random(1))
        self.assertIn(act, range(6))


if __name__ == "__main__":
    unittest.main()
