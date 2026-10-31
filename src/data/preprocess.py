
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from skimage.color import rgb2lab


def load_lab_pair(
    image_path: str | Path,
    image_size: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Load an RGB image and convert it to CIELAB.

    Returns:
        L:  shape (1, H, W), normalized to [0, 1]
        ab: shape (2, H, W), scaled by 128
    """
    if image_size <= 0:
        raise ValueError("image_size must be positive")

    with Image.open(image_path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        image = ImageOps.fit(
            image,
            (image_size, image_size),
            method=Image.Resampling.BICUBIC,
        )
        rgb = np.asarray(image, dtype=np.float32) / 255.0

    lab = rgb2lab(rgb).astype(np.float32)

    L = lab[:, :, 0:1] / 100.0
    ab = lab[:, :, 1:3] / 128.0

    # Convert HWC to CHW (channel-first format for PyTorch)
    L = np.transpose(L, (2, 0, 1))
    ab = np.transpose(ab, (2, 0, 1))

    return L, ab


from skimage.color import lab2rgb


def lab_to_rgb(
    L: np.ndarray,
    ab: np.ndarray,
) -> np.ndarray:
    """
    Reconstruct RGB from normalized Lab channels.

    Args:
        L:  (1, H, W), normalized to [0, 1]
        ab: (2, H, W), scaled by 128

    Returns:
        RGB image (H, W, 3), uint8
    """
    if L.ndim != 3 or ab.ndim != 3:
        raise ValueError("Expected channel-first 3D arrays")
    if L.shape[0] != 1 or ab.shape[0] != 2:
        raise ValueError("Expected 1 L channel and 2 ab channels")
    if L.shape[1:] != ab.shape[1:]:
        raise ValueError("L and ab spatial dimensions must match")

    lab = np.concatenate(
        [L * 100.0, ab * 128.0],
        axis=0,
    )

    lab = np.transpose(lab, (1, 2, 0))
    rgb = lab2rgb(lab)

    return np.clip(np.rint(rgb * 255), 0, 255).astype(np.uint8)

