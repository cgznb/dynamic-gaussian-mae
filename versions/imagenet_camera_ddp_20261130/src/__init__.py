"""Paper-aligned ViT-Base Gaussian MAE camera variants."""
from .imagenet_camera_gmae import (
    CAMERA_VARIANTS,
     LOSS_TARGETS,
    CameraHeadImageNetGMAE,
    CameraTokenImageNetGMAE,
    FixedCameraImageNetGMAE,
    PaperCameraGMAEBase,
    build_imagenet_camera_model,
)

__all__ = [
    "CAMERA_VARIANTS",
    "LOSS_TARGETS",
    "PaperCameraGMAEBase",
    "FixedCameraImageNetGMAE",
    "CameraHeadImageNetGMAE",
    "CameraTokenImageNetGMAE",
    "build_imagenet_camera_model",
]
