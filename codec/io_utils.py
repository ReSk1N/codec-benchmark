"""Lightweight RGB image I/O supporting BMP, PNG, and JPEG."""

from pathlib import Path
import numpy as np


def load_rgb_image(path: str | Path) -> np.ndarray:
    """Load an image as an (H, W, 3) uint8 RGB NumPy array."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")
    try:
        from PIL import Image

        with Image.open(path) as img:
            return np.asarray(img.convert("RGB"), dtype=np.uint8)
    except ImportError:
        import cv2

        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Failed to read image: {path}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def save_rgb_image(path: str | Path, rgb: np.ndarray) -> None:
    """Save an (H, W, 3) uint8 RGB NumPy array to disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.clip(rgb, 0, 255).astype(np.uint8)
    try:
        from PIL import Image

        Image.fromarray(arr, mode="RGB").save(path)
    except ImportError:
        import cv2

        cv2.imwrite(str(path), cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
