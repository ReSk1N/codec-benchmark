"""Image quality and rate-distortion metrics (PSNR, Gaussian-windowed SSIM, bpp)."""

import numpy as np


def compute_psnr(orig: np.ndarray, recon: np.ndarray) -> float:
    """Peak Signal-to-Noise Ratio (dB) between two uint8/float RGB images."""
    diff = orig.astype(np.float64) - recon.astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse == 0.0:
        return float("inf")
    return float(10.0 * np.log10((255.0 * 255.0) / mse))


def _gaussian_1d(size: int = 11, sigma: float = 1.5) -> np.ndarray:
    coords = np.arange(size, dtype=np.float64) - (size - 1) / 2.0
    g = np.exp(-(coords * coords) / (2.0 * sigma * sigma))
    return g / g.sum()


def _separable_conv2d(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Vectorized valid-mode separable 2D convolution using sliding_window_view."""
    k = len(kernel)
    # Convolve along rows
    row_win = np.lib.stride_tricks.sliding_window_view(img, k, axis=1)
    tmp = np.tensordot(row_win, kernel, axes=([-1], [0]))
    # Convolve along columns
    col_win = np.lib.stride_tricks.sliding_window_view(tmp, k, axis=0)
    return np.tensordot(col_win, kernel, axes=([-1], [0]))


def compute_ssim(orig: np.ndarray, recon: np.ndarray) -> float:
    """Luminance Structural Similarity Index (Wang et al. 2004) with 11x11 Gaussian window."""
    if orig.ndim == 3:
        w = np.array([0.299, 0.587, 0.114], dtype=np.float64)
        x = orig.astype(np.float64) @ w
        y = recon.astype(np.float64) @ w
    else:
        x = orig.astype(np.float64)
        y = recon.astype(np.float64)

    kernel = _gaussian_1d(11, 1.5)
    mu_x = _separable_conv2d(x, kernel)
    mu_y = _separable_conv2d(y, kernel)

    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x2 = np.maximum(0.0, _separable_conv2d(x * x, kernel) - mu_x2)
    sigma_y2 = np.maximum(0.0, _separable_conv2d(y * y, kernel) - mu_y2)
    sigma_xy = _separable_conv2d(x * y, kernel) - mu_xy

    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    num = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
    den = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
    return float(np.mean(num / den))


def compute_bpp(num_bytes: int, height: int, width: int) -> float:
    """Bits per pixel from compressed payload size in bytes."""
    return (num_bytes * 8.0) / float(height * width)
