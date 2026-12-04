"""Vectorized RGB <-> YCbCr 4:2:0 chroma subsampling and bilinear upsampling."""

import numpy as np

# Standard ITU-R BT.601 full-range conversion matrix (matching JPEG)
_RGB_TO_YCBCR = np.array(
    [
        [0.299, 0.587, 0.114],
        [-0.168736, -0.331264, 0.5],
        [0.5, -0.418688, -0.081312],
    ],
    dtype=np.float32,
)
_YCBCR_TO_RGB = np.linalg.inv(_RGB_TO_YCBCR).astype(np.float32)


def rgb_to_ycbcr_420(img_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert (H, W, 3) RGB uint8/float image to centered Y and 4:2:0 subsampled Cb, Cr.

    Returns level-shifted float32 arrays centered around 0 (range [-128, 127]) for JPEG DCT.
    """
    img = img_rgb.astype(np.float32)
    ycbcr = img @ _RGB_TO_YCBCR.T
    y = ycbcr[:, :, 0] - 128.0
    cb_full = ycbcr[:, :, 1]
    cr_full = ycbcr[:, :, 2]

    # 2x2 box-filter chroma subsampling (handles odd dimensions via edge padding)
    h, w = y.shape
    pad_h, pad_w = h % 2, w % 2
    if pad_h or pad_w:
        cb_full = np.pad(cb_full, ((0, pad_h), (0, pad_w)), mode="edge")
        cr_full = np.pad(cr_full, ((0, pad_h), (0, pad_w)), mode="edge")

    cb_420 = 0.25 * (
        cb_full[0::2, 0::2]
        + cb_full[0::2, 1::2]
        + cb_full[1::2, 0::2]
        + cb_full[1::2, 1::2]
    )
    cr_420 = 0.25 * (
        cr_full[0::2, 0::2]
        + cr_full[0::2, 1::2]
        + cr_full[1::2, 0::2]
        + cr_full[1::2, 1::2]
    )
    return y, cb_420, cr_420


def _upsample_2x_bilinear(ch: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Fully vectorized 2x bilinear chroma upsampling to (target_h, target_w)."""
    sh, sw = ch.shape
    out = np.empty((sh * 2, sw * 2), dtype=np.float32)

    # Place known samples on even grid
    out[0::2, 0::2] = ch

    # Interpolate odd rows on even columns
    if sh > 1:
        out[1 : 2 * sh - 1 : 2, 0::2] = 0.5 * (ch[:-1, :] + ch[1:, :])
    out[2 * sh - 1, 0::2] = ch[-1, :]

    # Interpolate odd columns across all rows
    if sw > 1:
        out[:, 1 : 2 * sw - 1 : 2] = 0.5 * (out[:, 0 : 2 * sw - 2 : 2] + out[:, 2 : 2 * sw : 2])
    out[:, 2 * sw - 1] = out[:, 2 * sw - 2]

    return out[:target_h, :target_w]


def ycbcr_420_to_rgb(y: np.ndarray, cb_420: np.ndarray, cr_420: np.ndarray) -> np.ndarray:
    """Convert level-shifted Y and 4:2:0 Cb/Cr back to (H, W, 3) uint8 RGB."""
    h, w = y.shape
    cb = _upsample_2x_bilinear(cb_420, h, w)
    cr = _upsample_2x_bilinear(cr_420, h, w)

    ycbcr = np.stack((y + 128.0, cb, cr), axis=-1)
    rgb = ycbcr @ _YCBCR_TO_RGB.T
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
