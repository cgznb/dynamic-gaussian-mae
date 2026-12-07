"""One sealed training source and checkpoint per evaluation process."""
from __future__ import annotations
import importlib.util
import sys
import types
from pathlib import Path
import torch
from .common import verify_inputs

GAUSSIAN_KEYS = ("means", "quats", "scales", "opacities", "colors")


def load_source_module(root, relative, name):
    spec = importlib.util.spec_from_file_location(name, Path(root) / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_source(root, family):
    # A private namespace permits count's relative .spatial_reader import without
    # ever importing an unrelated checkout's generic `src` package.
    namespace = "_unified_sealed_model_source"
    if namespace in sys.modules:
        old = Path(sys.modules[namespace].__path__[0]).resolve()
        if old != (Path(root) / "src").resolve():
            raise RuntimeError("One training source per process is required")
    else:
        pkg = types.ModuleType(namespace)
        pkg.__path__ = [str(Path(root) / "src")]
        sys.modules[namespace] = pkg
    relative = "src/imagenet_count_only_camera_gmae.py" if family == "count" else "src/paper_exact_gmae.py"
    mod = load_source_module(root, relative, namespace + ".model")
    data = load_source_module(root, "training/imagenet_data.py", "_unified_sealed_imagenet_data")
    return mod, data


class ModelAdapter:
    def __init__(self, entry, device, *, verify=True):
        if verify:
            verify_inputs(entry)
        self.entry = entry
        self.family = entry["family"]
        self.device = torch.device(device)
        source, self.data = load_source(entry["source_root"], self.family)
        checkpoint = torch.load(entry["checkpoint"], map_location="cpu", weights_only=False)
        if int(checkpoint["epoch"]) != int(entry["checkpoint_epoch"]):
            raise ValueError("Checkpoint epoch does not match sealed manifest")
        self.config = checkpoint["config"]
        if self.config.get("variant", self.config.get("camera_variant", entry["variant"])) != entry["variant"]:
            raise ValueError("Checkpoint variant does not match manifest")
        builder = source.build_imagenet_count_only_camera_model if self.family == "count" else source.build_paper_exact_gmae_model
        self.model = builder(entry["variant"], self.config["model_config"], self.config.get("camera_config"))
        self.model.load_state_dict(checkpoint["model"], strict=True)
        self.model.to(self.device).eval().requires_grad_(False)
        self.focal = float(self.config["focal_length"])
        self.scale = float(self.config["scale_factor"])
        self.meta = {"checkpoint_epoch": int(checkpoint["epoch"]), "checkpoint_step": int(checkpoint["step"]),
                     "checkpoint_best_val_mse": float(checkpoint["best_val_mse"]),
                     "parameters": sum(p.numel() for p in self.model.parameters()),
                     "focal_length": self.focal, "scale_factor": self.scale,
                     "camera_model": getattr(self.model, "camera_model", "ortho"),
                     "camera_shift_mode": getattr(self.model, "camera_shift_mode", "world_xy"),
                     "canonical_mode": getattr(self.model, "canonical_mode", "none"),
                     "count_mode": "deterministic_round_expected" if self.family == "count" else "fixed512"}
        del checkpoint

    def autocast(self, enabled=True):
        return torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=enabled and self.device.type == "cuda")

    @torch.no_grad()
    def encode(self, images):
        with self.autocast():
            tokens, _, _, _ = self.model.encode_visible(images, masking_ratio=0.0)
        if getattr(self.model, "pool", "cls") != "cls":
            raise ValueError("CLS/mean evaluation requires a model with a CLS token")
        return tokens[:, 0].float(), tokens[:, 1:].mean(1).float()

    @torch.no_grad()
    def decode(self, images, mask=0.0, permutation=None, *, forced_counts=None, amp=True):
        model = self.model
        with self.autocast(amp):
            if self.family == "symbreak":
                state = model.predict_view_state(images, focal_length=self.focal, scale_factor=self.scale,
                                                 masking_ratio=mask, rand_perm=permutation)
                # Canonicalization has already been applied to the FULL set.
                state["gaussians"] = [tuple(state[key][i].float() for key in GAUSSIAN_KEYS) for i in range(len(images))]
                state["counts"] = torch.full((len(images),), state["means"].shape[1], device=images.device, dtype=torch.long)
                return state
            encoded, patches, masked, visible = model.encode_visible(images, masking_ratio=mask, rand_perm=permutation)
            decoder_tokens = model.enc_to_dec(encoded)
            if model.pool == "cls":
                global_feature, features = decoder_tokens[:, 0], decoder_tokens[:, 1:]
            else:
                global_feature, features = decoder_tokens.mean(1), decoder_tokens
            rates = model.predict_intensity(features, visible, global_feature)
            counts, _, expected = model.sample_total(rates, "deterministic", forced_counts=forced_counts)
            batch = len(images)
            batch_indices = torch.arange(batch, device=images.device)[:, None]
            positions = model.decoder_pos_embedding.expand(batch, -1, -1)[batch_indices, visible]
            observed = features + positions.to(features.dtype)
            slots = int(counts.max().item())
            active = torch.arange(slots, device=images.device)[None] < counts[:, None]
            if slots:
                queries = model.gaussian_tokens[:slots].to(observed).unsqueeze(0).expand(batch, -1, -1)
                queries = queries.masked_fill(~active[..., None], 0)
                key_mask = torch.cat((torch.ones((batch, observed.shape[1]), device=images.device, dtype=torch.bool), active), 1)
                decoded = model.decoder(torch.cat((observed, queries), 1), key_mask=key_mask)
                decoded_visible = decoded[:, :observed.shape[1]]
                raw = model.to_gaussians(decoded[:, observed.shape[1]:]).float().masked_fill(~active[..., None], 0)
            else:
                decoded_visible = model.decoder(observed, key_mask=None)
                raw = observed.new_empty((batch, 0, 14), dtype=torch.float32)
            parameters = model._predict_camera_parameters(encoded, decoded_visible)
            cameras = images.new_tensor([self.focal, 0.0, 0.0]).expand(batch, -1) if parameters is None else model._camera_from_parameters(parameters, self.focal)
            gaussians = []
            for i, count in enumerate(counts.tolist()):
                if count:
                    gaussians.append(tuple(x.float() for x in model.decode_gaussian_params(raw[i, :count], self.scale)))
                else:
                    gaussians.append(tuple(raw.new_empty(shape) for shape in ((0, 3), (0, 4), (0, 3), (0,), (0, 3))))
        return {"gaussians": gaussians, "cameras": cameras.float(), "gt_patches": patches.float(),
                "masked_indices": masked, "unmasked_indices": visible, "counts": counts, "expected_count": expected}

    @torch.no_grad()
    def render_one(self, gaussians, camera=None):
        if len(gaussians[0]) == 0:
            return torch.ones((*self.model.image_size, 3), device=self.device, dtype=torch.float32)
        rgb, _, _ = self.model.rasterize(*gaussians, focal_length=self.focal, camera=camera)
        return rgb[0].float()

    @torch.no_grad()
    def render(self, state, camera=None):
        cameras = state["cameras"] if camera is None else camera.to(self.device).float()
        if cameras.ndim == 1:
            cameras = cameras[None].expand(len(state["gaussians"]), -1)
        if self.family == "symbreak":
            # Preserve configured native batched rendering for parity.
            arrays = [torch.stack([g[i] for g in state["gaussians"]]) for i in range(5)]
            return self.model.render_view_batch(*arrays, focal_length=self.focal, cameras=cameras)
        return torch.stack([self.render_one(g, cameras[i]).permute(2, 0, 1) for i, g in enumerate(state["gaussians"])])

    def patch_errors(self, prediction, state):
        error = (self.model.patchify(prediction.clamp(0, 1)).float() - state["gt_patches"].float()).square().mean(-1)
        full = error.mean(-1)
        idx = state["masked_indices"]
        masked = error.gather(1, idx).mean(-1) if idx.shape[1] else full
        return full, masked
