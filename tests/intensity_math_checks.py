#!/usr/bin/env python3
"""CPU mathematical oracles for the bounded Poisson count model.

The oracle enumerates independent Poisson probabilities with Python's math
module, normalizes only the accepted count vectors, and uses finite
differences of that expectation. It neither renders nor initializes CUDA.
"""
from __future__ import annotations

import itertools
import math
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.intensity_gmae import bounded_poisson_log_prob, bounded_poisson_statistics


def oracle(rates, maximum):
    vectors = [values for values in itertools.product(range(maximum + 1), repeat=len(rates))
               if sum(values) <= maximum]
    # This deliberately uses ordinary independent Poisson masses, rather than
    # the implementation's log-partition expression.
    masses = [math.prod(math.exp(-rate) * rate ** count / math.factorial(count)
                        for rate, count in zip(rates, values)) for values in vectors]
    retained = math.fsum(masses)
    probabilities = [mass / retained for mass in masses]
    return vectors, probabilities


def expected_reward(rates, maximum, reward):
    vectors, probabilities = oracle(rates, maximum)
    return math.fsum(probability * reward(values, rates)
                     for values, probability in zip(vectors, probabilities))


def finite_difference(rates, maximum, reward):
    result = []
    for index, value in enumerate(rates):
        step = min(1e-4 * max(1.0, value), value / 10)
        lower, upper = list(rates), list(rates)
        lower[index] -= step
        upper[index] += step
        result.append((expected_reward(upper, maximum, reward)
                       - expected_reward(lower, maximum, reward)) / (2 * step))
    return torch.tensor(result, dtype=torch.float64)


class BoundedPoissonMathematics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.cuda_was_initialized = torch.cuda.is_initialized()

    @classmethod
    def tearDownClass(cls):
        if not cls.cuda_was_initialized and torch.cuda.is_initialized():
            raise AssertionError("Mathematical checks must not initialize CUDA")

    def assert_tensor_close(self, actual, expected, *, atol=2e-5, rtol=2e-4):
        torch.testing.assert_close(actual.detach().double(),
                                   torch.as_tensor(expected, dtype=torch.float64),
                                   atol=atol, rtol=rtol)

    def test_joint_distribution_against_independent_poisson_oracle(self):
        for values, maximum in [((.001, .002), 4), ((.7, 1.3), 4),
                                ((2., 2.), 4), ((20., 30.), 4),
                                ((.2, .7, 1.1), 3), ((3., 4.), 0)]:
            with self.subTest(rates=values, maximum=maximum):
                counts, probabilities = oracle(values, maximum)
                rates = torch.tensor([values], dtype=torch.float64).expand(len(counts), -1)
                log_probability = bounded_poisson_log_prob(rates, torch.tensor(counts), maximum)
                self.assert_tensor_close(log_probability.exp(), probabilities, atol=2e-6)
                self.assertAlmostEqual(float(log_probability.exp().sum()), 1., places=5)
                expected = math.fsum(p * sum(n) for n, p in zip(counts, probabilities))
                _, _, actual_expected = bounded_poisson_statistics(rates[:1], maximum)
                self.assert_tensor_close(actual_expected[0], expected)

    def test_score_has_zero_expectation_and_tracks_each_cell(self):
        values, maximum = (.6, 1.4), 4
        counts, probabilities = oracle(values, maximum)
        rates = torch.tensor(values, dtype=torch.float64, requires_grad=True)
        log_probability = bounded_poisson_log_prob(
            rates[None].expand(len(counts), -1), torch.tensor(counts), maximum)
        score_mean = torch.autograd.grad(
            (log_probability * torch.tensor(probabilities)).sum(), rates)[0]
        self.assert_tensor_close(score_mean, [0., 0.], atol=2e-6)

        # A spatially asymmetric reward checks the cell-allocation gradient,
        # not only the total-count gradient.
        reward = lambda n, _: (sum(n) - 2.3) ** 2 + .4 * (n[0] - 1) ** 2 + .2 * n[1]
        expected_gradient = finite_difference(values, maximum, reward)
        for baseline in (0., 1.73):
            rates = torch.tensor(values, dtype=torch.float64, requires_grad=True)
            log_probability = bounded_poisson_log_prob(
                rates[None].expand(len(counts), -1), torch.tensor(counts), maximum)
            advantages = torch.tensor([reward(n, values) - baseline for n in counts])
            surrogate = (torch.tensor(probabilities) * advantages * log_probability).sum()
            actual_gradient = torch.autograd.grad(surrogate, rates)[0]
            self.assert_tensor_close(actual_gradient, expected_gradient)

    def test_full_pathwise_plus_score_gradient_matches_exact_expectation(self):
        values, maximum = (.8, 1.2), 4
        counts, probabilities = oracle(values, maximum)
        reward = lambda n, r: (sum(n) - r[0] - .3) ** 2 + .2 * n[1]
        expected_gradient = finite_difference(values, maximum, reward)
        rates = torch.tensor(values, dtype=torch.float64, requires_grad=True)
        count_tensor = torch.tensor(counts, dtype=torch.float64)
        reconstruction = (count_tensor.sum(-1) - rates[0] - .3).square() + .2 * count_tensor[:, 1]
        log_probability = bounded_poisson_log_prob(
            rates[None].expand(len(counts), -1), count_tensor.long(), maximum)
        fixed_weights = torch.tensor(probabilities, dtype=torch.float64)
        # Exactly the two required gradient paths. The expectation weights
        # remain fixed here because the score term supplies their derivative.
        objective = (fixed_weights * (reconstruction
                     + (reconstruction.detach() - 1.3) * log_probability)).sum()
        actual_gradient = torch.autograd.grad(objective, rates)[0]
        self.assert_tensor_close(actual_gradient, expected_gradient)

    def test_truncated_expectation_gradient_and_zero_cardinality(self):
        for values, maximum in [((.7, 1.3), 4), ((20., 30.), 4), ((3., 4.), 0)]:
            with self.subTest(rates=values, maximum=maximum):
                rates = torch.tensor([values], dtype=torch.float64, requires_grad=True)
                _, _, expected = bounded_poisson_statistics(rates, maximum)
                actual_gradient = torch.autograd.grad(expected.sum(), rates)[0][0]
                oracle_gradient = finite_difference(values, maximum, lambda n, _: sum(n))
                self.assert_tensor_close(actual_gradient, oracle_gradient, atol=1e-5)
                if maximum == 0:
                    self.assertEqual(float(expected), 0.)
                    log_probability = bounded_poisson_log_prob(rates, torch.zeros_like(rates), 0)
                    self.assertEqual(float(log_probability), 0.)
                elif sum(values) > 10 * maximum:
                    # At a binding cap the expected count saturates, so its
                    # gradient must not silently be the unbounded gradient 1.
                    self.assertLess(float(expected), maximum)
                    self.assertLess(float(actual_gradient.abs().max()), .01)


if __name__ == "__main__":
    unittest.main(verbosity=2)
