"""Evaluate native Camera Token predictions on the sealed epoch-100 crop pairs."""
from types import FunctionType

import numpy as np
import torch
from PIL import Image

import geometry


# The reference runner owns the ordered pairs, 50-source shards, error metrics
# and receipts. Include its digest here so the Token receipt binds both files.
REFERENCE_SHA256 = "b53dc39da4d3cf4dcc7e273e5b889b0832c2433171a9ca295b72426b4ebef5fa"


@torch.inference_mode()
def _infer_sources(adapter, groups, data_root):
    results = []
    for group in groups:
        source = group[0]
        with Image.open(data_root / source["relative_path"]) as image:
            if image.size != (int(source["width"]), int(source["height"])):
                raise ValueError("Image dimensions differ from the crop manifest")
            rgb = image.convert("RGB")
            views = [geometry._view(rgb, source, "a")]
            views.extend(geometry._view(rgb, row, "b") for row in group)

        # Token reads decoder features. predict_view_state runs the native
        # decoder and refinement head without invoking the Gaussian renderer.
        with adapter.autocast():
            state = adapter.model.predict_view_state(
                torch.stack(views).to(adapter.device),
                focal_length=adapter.focal,
                scale_factor=adapter.scale,
                masking_ratio=0.0,
            )
        results.append(state["cameras"].float().cpu().numpy())
    return np.stack(results)


def run_geometry(adapter, out, crop_csv, data_root):
    if adapter.model.camera_variant != "camera_token":
        raise ValueError("Token geometry requires a native Camera Token checkpoint")
    if geometry._sha(geometry.__file__) != REFERENCE_SHA256:
        raise ValueError("The reference crop evaluator differs from the sealed version")

    # The sealed single-model driver resolves its batched inference function
    # and its provenance file through module globals. Bind private globals for
    # this call so concurrent Fixed and Head evaluators retain their own state.
    reference = geometry.run_geometry
    namespace = dict(reference.__globals__, _infer_sources=_infer_sources, __file__=__file__)
    token_driver = FunctionType(reference.__code__, namespace, reference.__name__)
    return token_driver(adapter, out, crop_csv, data_root)
