#!/usr/bin/env python3
"""CPU acceptance checks for position-conditioned visible-token attention."""
from __future__ import annotations

import copy
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.spatial_reader import SpatialCrossAttentionReader, fourier_encode, patch_positions


class SpatialReaderChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(441)
        self.reader = SpatialCrossAttentionReader(dim=32, heads=4, query_chunk_size=3).eval()
        self.queries = torch.rand(2, 7, 2)
        self.features = torch.randn(2, 5, 32)
        self.positions = torch.rand(2, 5, 2)
        self.global_feature = torch.randn(2, 32)

    def forward(self, reader=None, **kwargs):
        return (reader or self.reader)(self.queries, self.features, self.positions,
                                       self.global_feature, **kwargs)

    def test_coordinates_and_fourier(self):
        positions = patch_positions(torch.tensor([[0, 1, 3, 4, 11]]), (3, 4))
        expected = torch.tensor([[[.125, 1 / 6], [.375, 1 / 6], [.875, 1 / 6],
                                   [.125, .5], [.875, 5 / 6]]])
        torch.testing.assert_close(positions, expected)
        encoded = fourier_encode(positions.to(torch.bfloat16), 4)
        self.assertEqual(encoded.shape, (1, 5, 18))
        self.assertEqual(encoded.dtype, torch.float32)
        self.assertTrue(torch.isfinite(encoded).all())
        torch.testing.assert_close(fourier_encode(positions, 0), positions)
        for indices in (torch.tensor([-1]), torch.tensor([12]), torch.tensor([0.])):
            with self.assertRaises(ValueError):
                patch_positions(indices, (3, 4))

    def test_query_positions_change_output_and_local_bias(self):
        moved = self.queries.clone()
        moved[:, 0] = 1 - moved[:, 0]
        original = self.forward()
        changed = self.reader(moved, self.features, self.positions, self.global_feature)
        self.assertGreater(float((original[:, 0] - changed[:, 0]).abs().max()), 1e-3)
        torch.testing.assert_close(original[:, 1:], changed[:, 1:])
        torch.testing.assert_close(self.reader.sigma, torch.full((3,), .25))
        _, diagnostic = self.forward(return_attention=True)
        self.assertEqual(diagnostic["weights"].dtype, torch.float32)
        self.assertEqual(diagnostic["weights"].shape, (2, 4, 7, 5))
        self.assertFalse(diagnostic["weights"].requires_grad)
        torch.testing.assert_close(diagnostic["weights"].sum(-1), torch.ones(2, 4, 7))

    def test_joint_visible_permutation_is_invariant(self):
        order = torch.tensor([4, 2, 0, 3, 1])
        permuted = self.reader(self.queries, self.features[:, order], self.positions[:, order], self.global_feature)
        torch.testing.assert_close(self.forward(), permuted, atol=2e-6, rtol=2e-5)

    def test_chunk_outputs_gradients_and_single_kv_projection(self):
        whole = copy.deepcopy(self.reader)
        whole.query_chunk_size = None
        calls = dict(key=0, value=0)

        def hook(name):
            def increment(*_):
                calls[name] += 1
            return increment

        key_hook = self.reader.to_k.register_forward_hook(hook("key"))
        value_hook = self.reader.to_v.register_forward_hook(hook("value"))
        features = self.features.clone().requires_grad_()
        other_features = self.features.clone().requires_grad_()
        chunk_output = self.reader(self.queries, features, self.positions, self.global_feature)
        whole_output = whole(self.queries, other_features, self.positions, self.global_feature)
        key_hook.remove()
        value_hook.remove()
        self.assertEqual(calls, dict(key=1, value=1))
        torch.testing.assert_close(chunk_output, whole_output, atol=2e-6, rtol=2e-5)
        coefficients = torch.randn_like(chunk_output)
        (chunk_output * coefficients).sum().backward()
        (whole_output * coefficients).sum().backward()
        torch.testing.assert_close(features.grad, other_features.grad, atol=3e-6, rtol=3e-5)
        for (name, parameter), (other_name, other_parameter) in zip(self.reader.named_parameters(), whole.named_parameters()):
            self.assertEqual(name, other_name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
            torch.testing.assert_close(parameter.grad, other_parameter.grad, atol=1e-5, rtol=5e-5,
                                       msg=lambda message: f"{name}: {message}")
        self.assertGreater(float(features.grad.abs().sum()), 0)

    def test_padding_extreme_values_and_query_mask(self):
        query_mask = torch.tensor([[True, False, True, True, False, True, True],
                                   [True, True, True, True, True, True, False]])
        key_mask = torch.tensor([[True, False, True, False, True],
                                 [False, True, True, True, False]])
        normal = self.forward(query_valid_mask=query_mask, visible_valid_mask=key_mask)
        features = self.features.masked_fill(~key_mask[..., None], float("inf"))
        positions = self.positions.masked_fill(~key_mask[..., None], float("nan"))
        queries = self.queries.masked_fill(~query_mask[..., None], float("inf"))
        extreme = self.reader(queries, features, positions, self.global_feature,
                               query_valid_mask=query_mask, visible_valid_mask=key_mask)
        torch.testing.assert_close(normal, extreme)
        self.assertEqual(int(torch.count_nonzero(extreme[~query_mask])), 0)
        # Removing masked keys entirely gives the same output for a valid image.
        subset = self.reader(self.queries[:1], self.features[:1, key_mask[0]],
                              self.positions[:1, key_mask[0]], self.global_feature[:1],
                              query_valid_mask=query_mask[:1])
        torch.testing.assert_close(normal[:1], subset, atol=2e-6, rtol=2e-5)
        broken = key_mask.clone()
        broken[0] = False
        with self.assertRaisesRegex(ValueError, "at least one valid"):
            self.forward(visible_valid_mask=broken)

    def test_empty_queries_and_diagnostic_bound(self):
        output, diagnostic = self.reader(self.queries[:, :0], self.features, self.positions,
                                         self.global_feature, return_attention=True)
        self.assertEqual(output.shape, (2, 0, 32))
        self.assertEqual(diagnostic["weights"].shape, (2, 4, 0, 5))
        queries = self.queries.repeat(1, 3, 1)
        output, diagnostic = self.reader(queries, self.features, self.positions,
                                         self.global_feature, return_attention=True)
        self.assertEqual(output.shape, (2, 21, 32))
        self.assertEqual(diagnostic["weights"].shape, (2, 4, 8, 5))

    def test_cpu_bf16_autocast_keeps_attention_fp32(self):
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            output, diagnostic = self.forward(return_attention=True)
            loss = (output.float() * torch.randn_like(output.float())).sum()
        loss.backward()
        self.assertTrue(torch.isfinite(output).all())
        self.assertEqual(diagnostic["weights"].dtype, torch.float32)
        for parameter in self.reader.parameters():
            self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_invalid_configuration_and_shapes(self):
        for kwargs in (dict(dim=31, heads=4), dict(depth=2), dict(query_chunk_size=0),
                        dict(dropout=-.1), dict(fourier_bands=-1)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                SpatialCrossAttentionReader(**kwargs)
        with self.assertRaises(ValueError):
            self.forward(query_valid_mask=torch.ones(2, 7))
        with self.assertRaises(ValueError):
            self.reader(self.queries, self.features[:, :0], self.positions[:, :0], self.global_feature)
        invalid = self.queries.clone()
        invalid[0, 0, 0] = 1.1
        with self.assertRaises(ValueError):
            self.reader(invalid, self.features, self.positions, self.global_feature)


if __name__ == "__main__":
    unittest.main(verbosity=2)
