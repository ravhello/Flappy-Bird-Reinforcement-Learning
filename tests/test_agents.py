from __future__ import annotations

import random
import unittest

from flappy_rl.agents import DISCOUNT, INITIAL_Q, MonteCarlo, SarsaLambda
from flappy_rl.benchmark import EVAL_SEEDS, Run, evaluate, train, training_episode_seed
from flappy_rl.environment import make_environment, reset_environment, trajectory_frame


class AlgorithmTests(unittest.TestCase):
    def test_monte_carlo_uses_first_visit_return_and_incremental_mean(self):
        agent = MonteCarlo(seed=11)
        pair = ((7, 0, 0), 0)
        agent.update_episode([(pair, 1.0), (pair, 2.0)])
        self.assertEqual(agent.visits[pair], 1)
        self.assertAlmostEqual(agent.value(pair), 1.0 + DISCOUNT * 2.0)
        agent.update_episode([(pair, 5.0)])
        self.assertEqual(agent.visits[pair], 2)
        self.assertAlmostEqual(agent.value(pair), (1.0 + DISCOUNT * 2.0 + 5.0) / 2.0)

    def test_sarsa_bootstraps_the_chosen_next_action_and_accumulates_trace(self):
        agent = SarsaLambda(seed=11)
        pair = ((7, 0, 0), 0)
        agent.values[(pair[0], 1)] = 100.0
        alpha, lambda_ = 0.1, 0.9
        agent.update(pair, 1.0, pair, alpha=alpha, lambda_=lambda_)
        first = INITIAL_Q + alpha * (1.0 + DISCOUNT * INITIAL_Q - INITIAL_Q)
        self.assertAlmostEqual(agent.value(pair), first)
        agent.update(pair, 1.0, None, alpha=alpha, lambda_=lambda_)
        expected = first + alpha * (1.0 - first) * (1.0 + DISCOUNT * lambda_)
        self.assertAlmostEqual(agent.value(pair), expected)
        self.assertEqual(agent.value((pair[0], 1)), 100.0)
        agent.reset_episode()
        self.assertEqual(agent.traces, {})

    def test_equal_step_budget_does_not_fake_a_monte_carlo_terminal(self):
        mc, mc_history = train(Run("monte_carlo", 11, 1, ()))
        sarsa, sarsa_history = train(Run("sarsa_lambda", 11, 1, ()))
        self.assertEqual(mc_history[-1]["cutoff"], "budget")
        self.assertEqual(sarsa_history[-1]["cutoff"], "budget")
        self.assertEqual(mc_history[-1]["total_env_steps"], 1)
        self.assertEqual(sarsa_history[-1]["total_env_steps"], 1)
        self.assertEqual(mc.values, {})
        self.assertEqual(len(sarsa.values), 1)
        self.assertAlmostEqual(next(iter(sarsa.values.values())),
                               INITIAL_Q + 0.1 * (1.0 + DISCOUNT * INITIAL_Q - INITIAL_Q))

    def test_held_out_seed_controls_pipe_sequence_independently_of_rng_state(self):
        environment = make_environment()
        seed = EVAL_SEEDS[0]

        def play():
            _, info = reset_environment(environment, seed)
            result = [trajectory_frame(environment, info, 0, None)]
            for step in range(1, 22):
                action = int(step % 5 != 3)
                _, _, terminal, cutoff, info = environment.step(action)
                result.append(trajectory_frame(environment, info, step, action))
                if terminal or cutoff:
                    break
            return result

        try:
            first = play()
            random.seed(9876)
            second = play()
            self.assertEqual(first, second)
            self.assertGreater(len(first), 10)
            self.assertNotIn(training_episode_seed(11, 1), EVAL_SEEDS)
        finally:
            environment.close()

    def test_evaluation_horizon_does_not_change_training(self):
        short = Run("sarsa_lambda", 11, 12, (EVAL_SEEDS[0],), eval_max_steps=1)
        longer = Run("sarsa_lambda", 11, 12, (EVAL_SEEDS[0],), eval_max_steps=2)
        first_policy, first_history = train(short)
        second_policy, second_history = train(longer)
        self.assertEqual(first_history, second_history)
        self.assertEqual(first_policy.values, second_policy.values)
        for run, policy in ((short, first_policy), (longer, second_policy)):
            records, _ = evaluate(run, policy)
            self.assertEqual(records[0]["steps"], run.eval_max_steps)
            self.assertEqual(records[0]["cutoff"], "max_steps")


if __name__ == "__main__":
    unittest.main()
