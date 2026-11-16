"""CPU contracts for source fidelity, hidden-content isolation and cache safety."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
from torch.nn import functional as F

SUITE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SUITE))
from encoder import FrozenEncoder, Transformer, encoder_state, make_visible_mask
import extract


CONFIG = dict(image_size=[16, 24], patch_size=4, channels=3, encoder_dim=16,
              encoder_depth=2, encoder_heads=2, encoder_dim_head=8, pool="cls",
              dropout=.2, emb_dropout=.1)


def synthetic_state(config=CONFIG):
    # Source-style state, constructed independently of the loader's selection.
    dim, patch_dim = config["encoder_dim"], config["channels"] * config["patch_size"] ** 2
    emb = torch.nn.Sequential(torch.nn.LayerNorm(patch_dim), torch.nn.Linear(patch_dim, dim),
                              torch.nn.LayerNorm(dim))
    trunk = Transformer(dim, config["encoder_depth"], config["encoder_heads"],
                         config["encoder_dim_head"], dim * 4, config["dropout"])
    count = config["image_size"][0] * config["image_size"][1] // config["patch_size"] ** 2
    state = {"patch_to_emb." + key: value for key, value in emb.state_dict().items()}
    state.update({"encoder." + key: value for key, value in trunk.state_dict().items()})
    state.update(pos_embedding=torch.randn(1, count + 1, dim), cls_token=torch.randn(1, 1, dim))
    return state


class EncoderContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(19)
        self.state = synthetic_state()
        self.model = FrozenEncoder(CONFIG, self.state)
        self.images = torch.rand(2, 3, 16, 24)

    def test_mask_batch_order_and_nested_corruption(self):
        names = ["000001.jpg", "000100.jpg"]
        first = make_visible_mask(names, "mask50", 1044, 24)
        reordered = make_visible_mask(list(reversed(names)), "mask50", 1044, 24)
        self.assertTrue(torch.equal(first, reordered.flip(0)))
        self.assertTrue(torch.equal(first[:1], make_visible_mask(names[:1], "mask50", 1044, 24)))
        more = make_visible_mask(names, "mask75", 1044, 24)
        self.assertTrue(bool((~more | first).all()))
        self.assertEqual(first.sum(1).tolist(), [12, 12])
        self.assertEqual(more.sum(1).tolist(), [6, 6])
        self.assertFalse(torch.equal(first, make_visible_mask(names, "mask50", 1045, 24)))

    def test_hidden_content_and_spatial_denominators(self):
        mask = make_visible_mask(["000001.jpg", "000002.jpg"], "mask75", 1044, 24)
        changed = self.images.clone()
        pixels = mask.reshape(2, 1, 4, 6).repeat_interleave(4, 2).repeat_interleave(4, 3)
        changed = torch.where(pixels, changed, torch.randn_like(changed) * 100)
        result = self.model(self.images, mask)
        other = self.model(changed, mask)
        self.assertTrue(torch.equal(result["global"], other["global"]))
        self.assertTrue(torch.equal(result["spatial"], other["spatial"]))
        tokens = result["patch_features"]
        self.assertTrue(torch.equal(tokens[~mask], torch.zeros_like(tokens[~mask])))
        manual_global = tokens.sum(1) / mask.sum(1, keepdim=True)
        torch.testing.assert_close(result["global"], manual_global)
        grid = tokens.transpose(1, 2).reshape(2, 16, 4, 6)
        den = F.adaptive_avg_pool2d(mask.reshape(2, 1, 4, 6).float(), (4, 4))
        manual = F.adaptive_avg_pool2d(grid, (4, 4)) / den.clamp_min(1e-12)
        manual = manual.masked_fill(den == 0, 0).permute(0, 2, 3, 1).reshape(2, -1)
        torch.testing.assert_close(result["spatial"], manual)
        self.assertTrue(bool(torch.isfinite(result["spatial"]).all()))

    def test_frozen_and_batch_independent_outputs(self):
        self.model.train()
        self.assertFalse(self.model.training)
        self.assertFalse(any(p.requires_grad for p in self.model.parameters()))
        mask = make_visible_mask(["000001.jpg", "000002.jpg"], "mask50", 1044, 24)
        batch = self.model(self.images, mask)
        single = self.model(self.images[:1], mask[:1])
        torch.testing.assert_close(batch["global"][:1], single["global"], rtol=1e-5, atol=1e-6)
        self.assertEqual(tuple(batch["spatial"].shape), (2, 256))

    def test_strict_subset_loading_and_export(self):
        prefixed = {"module.model.backbone." + key: value for key, value in self.state.items()}
        prefixed["module.model.backbone.decoder.unused"] = torch.zeros(1)
        reloaded = FrozenEncoder(CONFIG, prefixed)
        torch.testing.assert_close(reloaded(self.images)["global"], self.model(self.images)["global"])
        bad = dict(self.state)
        bad.pop("encoder.norm.weight")
        with self.assertRaises(RuntimeError):
            FrozenEncoder(CONFIG, bad)
        with self.assertRaises(ValueError):
            encoder_state(dict(self.state, **{"backbone.cls_token": self.state["cls_token"]}))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "encoder.pt"
            torch.save(dict(model_config=CONFIG, state_dict=self.state), path)
            loaded = FrozenEncoder.load(path)
            torch.testing.assert_close(loaded(self.images)["global"], self.model(self.images)["global"])

    def test_actual_repository_encoder_fidelity(self):
        source = SUITE.parents[1] / "src" / "gmae.py"
        spec = importlib.util.spec_from_file_location("source_gmae_encoder_fidelity", source)
        upstream = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(upstream)
        except ModuleNotFoundError as exc:
            if exc.name in {"gsplat", "omegaconf"}:
                self.skipTest(f"Optional source-comparison environment dependency unavailable: {exc.name}")
            raise
        source_model = upstream.GMAE(**CONFIG, decoder_dim=16, decoder_depth=1,
                                     decoder_heads=2, decoder_dim_head=8, num_gaussians=8).eval()
        frozen = FrozenEncoder(CONFIG, source_model.state_dict())
        for condition in ("clean", "mask50", "mask75"):
            mask = make_visible_mask(["000001.jpg", "000002.jpg"], condition, 1044, 24)
            with torch.no_grad():
                patches = source_model.to_patch(self.images)
                tokens = source_model.patch_to_emb(patches)
                cls = source_model.cls_token.expand(2, -1, -1)
                all_tokens = torch.cat((cls, tokens), 1) + source_model.pos_embedding
                visible = all_tokens[:, 1:][mask].reshape(2, -1, 16)
                encoded = source_model.encoder(torch.cat((all_tokens[:, :1], visible), 1))
            outputs = frozen(self.images, mask)
            torch.testing.assert_close(outputs["cls_features"], encoded[:, 0], rtol=0, atol=0)
            torch.testing.assert_close(outputs["patch_features"][mask], encoded[:, 1:].reshape(-1, 16), rtol=0, atol=0)

    def test_streaming_cache_completion_and_identity(self):
        class TinyData(torch.utils.data.Dataset):
            def __init__(self, root, names):
                self.names = names

            def __len__(self):
                return len(self.names)

            def __getitem__(self, index):
                return torch.full((3, 16, 24), index / 10), self.names[index]

        metadata = dict(names=["000001.jpg", "000002.jpg", "000003.jpg"], splits=np.array([1, 1, 1]),
                        hashes={"list_eval_partition.txt": {"sha256": "fixture"}})
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            checkpoint = folder / "encoder.pt"
            torch.save(dict(model_config=CONFIG, state_dict=self.state), checkpoint)
            args = argparse.Namespace(checkpoint=checkpoint, data_root=folder, split="val", condition="mask75",
                                      outdir=folder / "cache", batch_size=2, workers=0, device="cpu",
                                      mask_seed=1044, model_id="tiny", limit=2, torch_threads=2)
            with mock.patch.object(extract, "load_metadata", return_value=metadata), mock.patch.object(extract, "CelebADataset", TinyData):
                receipt = extract.extract(args)
                self.assertTrue(receipt["completed"])
                self.assertEqual(receipt["execution_kind"], "bounded_probe")
                self.assertEqual(np.load(args.outdir / "global.npy", mmap_mode="r").shape, (2, 16))
                self.assertEqual(json.loads((args.outdir / "names.json").read_text()), metadata["names"][:2])
                self.assertEqual(extract.extract(args), receipt)
                args.limit = None
                with self.assertRaises(ValueError):
                    extract.extract(args)


if __name__ == "__main__":
    unittest.main()
