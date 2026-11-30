#!/usr/bin/env python
"""Learnable-camera variants of the original Gaussian MAE.

The Gaussian decoder is kept unchanged.  The learnable variants add an
independent camera readout after the original encoder/decoder path and predict
an unconstrained camera code:

    [log focal-scale, x-translation, y-translation]

The code is converted to a positive focal length with an exponential map, but
there is no camera label, prior, hard range, or camera-related loss.  The only
training objective is the final rendered-image MSE.  The readout follows the
public MAE/DINOv2/VGGT design pattern: pre-norm Transformer blocks, an MLP
ratio of four, LayerScale, a dedicated camera token for token-based reading,
and iterative refinement.  The final camera branch is zero-initialized, so
the learnable variants start from the same rendering point as the fixed-camera
baseline while remaining free to move under reconstruction supervision.
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from gsplat import rasterization

from .gmae import GMAE, compiler_disable


class LayerScale(nn.Module):
    """Per-channel residual scale used by DINOv2/VGGT-style blocks."""

    def __init__(self, dim: int, init_values: float):
        super().__init__()
        if init_values <= 0:
            raise ValueError("init_values must be positive")
        self.gamma = nn.Parameter(torch.full((dim,), float(init_values)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class CameraTransformerBlock(nn.Module):
    """Pre-norm self-attention block with LayerScale residuals."""

    def __init__(
        self,
        dim: int,
        heads: int,
        mlp_ratio: float = 4.0,
        layer_scale_init: float = 0.01,
        dropout: float = 0.0,
    ):
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"camera dimension {dim} must be divisible by heads {heads}")
        if mlp_ratio <= 0:
            raise ValueError("mlp_ratio must be positive")

        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attention = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=heads,
            dropout=dropout,
            batch_first=True,
            bias=True,
        )
        self.layer_scale1 = LayerScale(dim, layer_scale_init)

        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )
        self.layer_scale2 = LayerScale(dim, layer_scale_init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normalized = self.norm1(x)
        attended, _ = self.attention(
            normalized,
            normalized,
            normalized,
            need_weights=False,
        )
        x = x + self.layer_scale1(attended)
        x = x + self.layer_scale2(self.mlp(self.norm2(x)))
        return x


class CameraCrossAttentionBlock(nn.Module):
    """Pre-norm cross-attention block for a camera query and visible tokens."""

    def __init__(
        self,
        dim: int,
        heads: int,
        mlp_ratio: float = 4.0,
        layer_scale_init: float = 0.01,
        dropout: float = 0.0,
    ):
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"camera dimension {dim} must be divisible by heads {heads}")
        if mlp_ratio <= 0:
            raise ValueError("mlp_ratio must be positive")

        self.query_norm = nn.LayerNorm(dim, eps=1e-6)
        self.context_norm = nn.LayerNorm(dim, eps=1e-6)
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=heads,
            dropout=dropout,
            batch_first=True,
            bias=True,
        )
        self.layer_scale1 = LayerScale(dim, layer_scale_init)

        self.ffn_norm = nn.LayerNorm(dim, eps=1e-6)
        hidden_dim = int(dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )
        self.layer_scale2 = LayerScale(dim, layer_scale_init)

    def forward(self, query: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        attended, _ = self.cross_attention(
            self.query_norm(query),
            self.context_norm(context),
            self.context_norm(context),
            need_weights=False,
        )
        query = query + self.layer_scale1(attended)
        query = query + self.layer_scale2(self.ffn(self.ffn_norm(query)))
        return query


class CameraContextReader(nn.Module):
    """Read visible decoder features with an independent learned camera token."""

    def __init__(
        self,
        input_dim: int,
        dim: int,
        heads: int,
        depth: int = 1,
        mlp_ratio: float = 4.0,
        layer_scale_init: float = 0.01,
        dropout: float = 0.0,
    ):
        super().__init__()
        if depth <= 0:
            raise ValueError("camera reader depth must be positive")
        self.input_projection = (
            nn.Identity() if input_dim == dim else nn.Linear(input_dim, dim)
        )
        self.query_token = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.trunc_normal_(self.query_token, std=0.02)
        self.blocks = nn.ModuleList(
            [
                CameraCrossAttentionBlock(
                    dim=dim,
                    heads=heads,
                    mlp_ratio=mlp_ratio,
                    layer_scale_init=layer_scale_init,
                    dropout=dropout,
                )
                for _ in range(depth)
            ]
        )
        self.output_norm = nn.LayerNorm(dim, eps=1e-6)

    def forward(self, visible_features: torch.Tensor) -> torch.Tensor:
        if visible_features.ndim != 3:
            raise ValueError("visible_features must have shape [batch, tokens, dim]")
        batch = visible_features.shape[0]
        context = self.input_projection(visible_features)
        query = self.query_token.expand(batch, -1, -1)
        for block in self.blocks:
            query = block(query, context)
        return self.output_norm(query)


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """AdaLN modulation used by VGGT's iterative camera head."""

    return x * (1.0 + scale) + shift


class CameraPoseRefinementHead(nn.Module):
    """VGGT-style iterative refiner for the three raw camera variables."""

    target_dim = 3

    def __init__(
        self,
        dim: int = 384,
        heads: int = 6,
        depth: int = 4,
        iterations: int = 4,
        mlp_ratio: float = 4.0,
        layer_scale_init: float = 0.01,
        dropout: float = 0.0,
    ):
        super().__init__()
        if depth <= 0:
            raise ValueError("camera trunk depth must be positive")
        if iterations <= 0:
            raise ValueError("camera iterations must be positive")
        if dim % heads != 0:
            raise ValueError(f"camera dimension {dim} must be divisible by heads {heads}")
        if dim < 2:
            raise ValueError("camera dimension must be at least two")

        self.dim = int(dim)
        self.iterations = int(iterations)
        self.trunk = nn.Sequential(
            *[
                CameraTransformerBlock(
                    dim=dim,
                    heads=heads,
                    mlp_ratio=mlp_ratio,
                    layer_scale_init=layer_scale_init,
                    dropout=dropout,
                )
                for _ in range(depth)
            ]
        )
        self.token_norm = nn.LayerNorm(dim, eps=1e-6)
        self.trunk_norm = nn.LayerNorm(dim, eps=1e-6)

        self.empty_camera_tokens = nn.Parameter(torch.zeros(1, 1, self.target_dim))
        self.embed_camera = nn.Linear(self.target_dim, dim)
        self.camera_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, 3 * dim, bias=True),
        )
        self.adaln_norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.camera_branch = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim // 2, self.target_dim),
        )
        # Start from the neutral camera code and let reconstruction learn it.
        # The output is not regularized toward zero; zero is only initialization.
        nn.init.zeros_(self.camera_branch[-1].weight)
        nn.init.zeros_(self.camera_branch[-1].bias)

    def forward(
        self,
        seed_tokens: torch.Tensor,
        *,
        iterations: int | None = None,
        return_all: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        if seed_tokens.ndim == 2:
            seed_tokens = seed_tokens.unsqueeze(1)
        if seed_tokens.ndim != 3 or seed_tokens.shape[-1] != self.dim:
            raise ValueError(f"seed_tokens must have shape [batch, tokens, {self.dim}]")
        num_iterations = self.iterations if iterations is None else int(iterations)
        if num_iterations <= 0:
            raise ValueError("iterations must be positive")

        camera_tokens = self.token_norm(seed_tokens)
        predicted = None
        predictions = []
        for _ in range(num_iterations):
            if predicted is None:
                state = self.embed_camera(
                    self.empty_camera_tokens.expand(seed_tokens.shape[0], seed_tokens.shape[1], -1)
                )
            else:
                # Match VGGT: each refinement step sees the previous state but
                # does not backpropagate through all earlier refinement steps.
                state = self.embed_camera(predicted.detach())

            shift, scale, gate = self.camera_modulation(state).chunk(3, dim=-1)
            modulated = camera_tokens + gate * _modulate(
                self.adaln_norm(camera_tokens), shift, scale
            )
            trunk_output = self.trunk(modulated)
            delta = self.camera_branch(self.trunk_norm(trunk_output))
            predicted = delta if predicted is None else predicted + delta
            predictions.append(predicted)

        final_prediction = predicted[:, 0]
        if return_all:
            return final_prediction, [prediction[:, 0] for prediction in predictions]
        return final_prediction


class CameraGMAEBase(GMAE):
    """Shared forward and differentiable, reconstruction-only camera learning."""

    camera_variant = "camera_base"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def _predict_camera_parameters(
        self,
        encoded_tokens: torch.Tensor,
        decoded_tokens: torch.Tensor,
        visible_count: int,
    ) -> torch.Tensor:
        raise NotImplementedError

    def _camera_from_parameters(
        self, camera_parameters: torch.Tensor, base_focal_length: float
    ) -> torch.Tensor:
        """Map ``[log(focal/base), tx, ty]`` to ``[focal, tx, ty]``.

        ``base_focal_length`` defines the neutral initialization and coordinate
        scale only.  It is not a target value and does not appear in the loss.
        The exponential is a validity-preserving parameterization for focal
        length; translation outputs are fully unconstrained.
        """

        camera_parameters = camera_parameters.float()
        if camera_parameters.ndim != 2 or camera_parameters.shape[-1] != 3:
            raise ValueError("camera_parameters must have shape [batch, 3]")
        base_focal = camera_parameters.new_tensor(float(base_focal_length))
        focal = base_focal * torch.exp(camera_parameters[:, 0])
        tx = camera_parameters[:, 1]
        ty = camera_parameters[:, 2]
        return torch.stack((focal, tx, ty), dim=-1)

    def forward(
        self,
        img,
        focal_length=150.0,
        scale_factor=0.15,
        return_imgs=False,
        loss_reduction="sum",
        return_mask=False,
        return_aux=False,
    ):
        if loss_reduction not in {"sum", "mean"}:
            raise ValueError("loss_reduction must be 'sum' or 'mean'")
        device = img.device
        dtype = img.dtype

        # 1. Patchify.
        patches = self.to_patch(img)
        tokens = self.patch_to_emb(patches)
        batch, num_patches, _ = tokens.shape

        # 2. Add positional embeddings.
        if self.pool == "cls":
            cls_tokens = self.cls_token.expand(batch, -1, -1)
            tokens = torch.cat((cls_tokens, tokens), dim=1)
            tokens = tokens + self.pos_embedding[:, :(num_patches + 1)]
        else:
            tokens = tokens + self.pos_embedding[:, 1:(num_patches + 1)]
        tokens = self.dropout(tokens)

        # 3. Masking, matching the original GMAE implementation.
        num_to_mask = int(self.masking_ratio * num_patches)
        total_tokens_for_masking = tokens.shape[1] - 1 if self.pool == "cls" else tokens.shape[1]
        rand_indices = torch.rand(batch, total_tokens_for_masking, device=device).argsort(dim=-1)
        masked_indices = rand_indices[:, :num_to_mask]
        unmasked_indices = rand_indices[:, num_to_mask:]
        patch_tokens = tokens[:, 1:] if self.pool == "cls" else tokens
        batch_range = torch.arange(batch, device=device)[:, None]
        unmasked_tokens = patch_tokens[batch_range, unmasked_indices]
        if self.pool == "cls":
            cls_tok = tokens[:, 0].unsqueeze(1)
            tokens_for_encoder = torch.cat((cls_tok, unmasked_tokens), dim=1)
        else:
            tokens_for_encoder = unmasked_tokens

        # 4. Original encoder.
        encoded_tokens = self.encoder(tokens_for_encoder)
        decoder_tokens = self.enc_to_dec(encoded_tokens)

        # 5. Original visible decoder tokens plus the learned Gaussian bank.
        if self.pool == "cls":
            unmasked_decoder_tokens = decoder_tokens[:, 1:]
        else:
            unmasked_decoder_tokens = decoder_tokens
        unmasked_decoder_tokens = unmasked_decoder_tokens + self.feat_pos_emb.weight
        gaussian_tokens = self.gaussian_tokens.to(device)
        if self.add_gauss_pos:
            gaussian_tokens = gaussian_tokens + self.gaussian_pos_emb.weight
        gaussian_tokens = gaussian_tokens.unsqueeze(0).expand(batch, -1, -1).to(device, dtype)
        all_decoder_tokens = torch.cat((unmasked_decoder_tokens, gaussian_tokens), dim=1)

        # 6. Keep the original Gaussian decoder untouched.  The camera branch
        # reads its result independently and does not change decoder attention.
        decoded_tokens = self.decoder(all_decoder_tokens)
        visible_count = unmasked_decoder_tokens.shape[1]
        camera_parameters = self._predict_camera_parameters(
            encoded_tokens, decoded_tokens, visible_count
        )
        cameras = self._camera_from_parameters(camera_parameters, focal_length)

        # 7. Predict and rasterize Gaussian primitives.
        gaussian_params = self.to_gaussians(decoded_tokens[:, visible_count:])
        reconstruction_loss = img.new_zeros((), dtype=torch.float32)
        pred_imgs = []
        pos = []
        cols = []
        for index, (gaussian_param, gt_img) in enumerate(zip(gaussian_params, img)):
            means, quats, scales, opacities, colors = self.decode_gaussian_params(
                gaussian_param.float(), scale_factor
            )
            rgb_image, _, _ = self.rasterize(
                means,
                quats,
                scales,
                opacities,
                colors,
                focal_length=focal_length,
                camera=cameras[index],
            )
            rgb_image = rgb_image[0].permute(2, 0, 1)
            if return_imgs:
                pred_imgs.append(rgb_image)
                pos.append(means)
                cols.append(colors)
            reconstruction_loss = reconstruction_loss + F.mse_loss(
                rgb_image.float(), gt_img.float()
            )

        if loss_reduction == "mean":
            reconstruction_loss = reconstruction_loss / batch
        # Camera parameters are learned only through the rendered-image MSE.
        # This diagnostic is deliberately detached and is never added to loss.
        camera_output_energy = camera_parameters.detach().float().square().mean()
        loss = reconstruction_loss

        aux = {
            "reconstruction_mse": reconstruction_loss,
            "camera_output_energy": camera_output_energy,
            "camera_parameters": camera_parameters.detach(),
            "camera": cameras.detach(),
        }
        if return_imgs:
            outputs = (
                loss,
                torch.stack(pred_imgs, dim=0),
                torch.stack(pos, dim=0),
                torch.stack(cols, dim=0),
            )
            if return_mask:
                patch_mask = torch.zeros(batch, num_patches, device=device, dtype=torch.bool)
                patch_mask.scatter_(1, masked_indices, True)
                patch_mask = patch_mask.reshape(
                    batch,
                    1,
                    self.image_size[0] // self.patch_size[0],
                    self.image_size[1] // self.patch_size[1],
                )
                mask = patch_mask.repeat_interleave(self.patch_size[0], 2).repeat_interleave(
                    self.patch_size[1], 3
                )
                outputs = (*outputs, mask)
            if return_aux:
                outputs = (*outputs, aux)
            return outputs
        if return_aux:
            return loss, aux
        return loss

    @compiler_disable(recursive=True)
    def rasterize(
        self,
        means,
        quats,
        scales,
        opacities,
        colors,
        focal_length: float = 175.0,
        camera: torch.Tensor | None = None,
        dtype: torch.dtype = torch.float32,
    ):
        device = means.device
        input_dtype = means.dtype
        image_height, image_width = self.image_size

        # gsplat's current CUDA path does not backpropagate through Ks.  For an
        # orthographic camera, focal scaling is exactly equivalent to scaling
        # the x/y rows of the world-to-camera matrix while keeping Ks fixed.
        # This preserves the same projected means and covariances and keeps the
        # focal residual on the differentiable viewmat path.
        base_focal = means.new_tensor(float(focal_length), dtype=dtype)
        zero = base_focal.new_zeros(())
        one = base_focal.new_ones(())
        if camera is None:
            focal = base_focal
            tx = zero
            ty = zero
        else:
            camera = camera.to(device=device, dtype=dtype)
            focal, tx, ty = camera.unbind(dim=-1)
        zoom = focal / base_focal
        camera_tx = zoom * tx
        camera_ty = zoom * ty
        cx = base_focal.new_tensor(image_width / 2.0)
        cy = base_focal.new_tensor(image_height / 2.0)
        depth = base_focal.new_tensor(5.0)

        viewmat = torch.stack(
            (
                torch.stack((zoom, zero, zero, camera_tx)),
                torch.stack((zero, zoom, zero, camera_ty)),
                torch.stack((zero, zero, one, depth)),
                torch.stack((zero, zero, zero, one)),
            )
        ).unsqueeze(0)
        # Keep the baseline intrinsics fixed; predicted focal is represented by
        # the differentiable orthographic view transform above.
        Ks = torch.stack(
            (
                torch.stack((base_focal, zero, cx)),
                torch.stack((zero, base_focal, cy)),
                torch.stack((zero, zero, one)),
            )
        ).unsqueeze(0)

        # gsplat's CUDA kernels require float32 even when the transformer uses
        # AMP.  The viewmat remains connected to the camera prediction graph.
        with torch.autocast(device_type=device.type, enabled=False):
            rgb_image, alpha, metadata = rasterization(
                means.to(dtype),
                quats.to(dtype),
                scales.to(dtype),
                opacities.to(dtype),
                colors.to(dtype),
                viewmat,
                Ks,
                image_width,
                image_height,
                camera_model="ortho",
                rasterize_mode="classic",
                packed=False,
                backgrounds=torch.ones((1, 3), device=device, dtype=dtype),
            )
        return rgb_image.to(input_dtype), alpha.to(input_dtype), metadata


class CameraHeadGMAE(CameraGMAEBase):
    """Read the encoder global feature with a direct camera seed token."""

    camera_variant = "camera_head"

    def __init__(
        self,
        *args,
        camera_dim: int = 384,
        camera_heads: int = 6,
        camera_trunk_depth: int = 4,
        camera_iterations: int = 4,
        camera_mlp_ratio: float = 4.0,
        camera_layer_scale_init: float = 0.01,
        camera_dropout: float = 0.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        input_dim = self.encoder.norm.normalized_shape[0]
        self.camera_input_projection = nn.Sequential(
            nn.LayerNorm(input_dim, eps=1e-6),
            nn.Linear(input_dim, camera_dim),
        )
        self.camera_pose_head = CameraPoseRefinementHead(
            dim=camera_dim,
            heads=camera_heads,
            depth=camera_trunk_depth,
            iterations=camera_iterations,
            mlp_ratio=camera_mlp_ratio,
            layer_scale_init=camera_layer_scale_init,
            dropout=camera_dropout,
        )

    def _predict_camera_parameters(self, encoded_tokens, decoded_tokens, visible_count):
        if self.pool == "cls":
            global_feature = encoded_tokens[:, 0]
        else:
            global_feature = encoded_tokens.mean(dim=1)
        seed = self.camera_input_projection(global_feature).unsqueeze(1)
        return self.camera_pose_head(seed)


class CameraTokenGMAE(CameraGMAEBase):
    """Read visible decoder features with an independent learned camera token."""

    camera_variant = "camera_token"

    def __init__(
        self,
        *args,
        camera_dim: int = 384,
        camera_heads: int = 6,
        camera_reader_depth: int = 1,
        camera_trunk_depth: int = 4,
        camera_iterations: int = 4,
        camera_mlp_ratio: float = 4.0,
        camera_layer_scale_init: float = 0.01,
        camera_dropout: float = 0.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.camera_reader = CameraContextReader(
            input_dim=self.decoder_dim,
            dim=camera_dim,
            heads=camera_heads,
            depth=camera_reader_depth,
            mlp_ratio=camera_mlp_ratio,
            layer_scale_init=camera_layer_scale_init,
            dropout=camera_dropout,
        )
        self.camera_pose_head = CameraPoseRefinementHead(
            dim=camera_dim,
            heads=camera_heads,
            depth=camera_trunk_depth,
            iterations=camera_iterations,
            mlp_ratio=camera_mlp_ratio,
            layer_scale_init=camera_layer_scale_init,
            dropout=camera_dropout,
        )

    def _predict_camera_parameters(self, encoded_tokens, decoded_tokens, visible_count):
        visible_features = decoded_tokens[:, :visible_count]
        camera_seed = self.camera_reader(visible_features)
        return self.camera_pose_head(camera_seed)


def build_camera_model(variant: str, model_config: dict, camera_config: dict):
    """Construct one of the three matched experiment variants."""

    if variant == "fixed":
        return GMAE(**model_config)
    if variant == "camera_head":
        return CameraHeadGMAE(**model_config, **camera_config)
    if variant == "camera_token":
        return CameraTokenGMAE(**model_config, **camera_config)
    raise ValueError(f"Unknown camera variant: {variant}")
