"""Multi-level 2D Discrete Wavelet Transform (Haar & CDF 5/3 lifting) in pure NumPy."""

import numpy as np


def _dwt1d_haar(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    even = x[..., 0::2]
    odd = x[..., 1::2]
    inv_sqrt2 = np.float32(1.0 / np.sqrt(2.0))
    low = (even + odd) * inv_sqrt2
    high = (even - odd) * inv_sqrt2
    return low, high


def _idwt1d_haar(low: np.ndarray, high: np.ndarray) -> np.ndarray:
    inv_sqrt2 = np.float32(1.0 / np.sqrt(2.0))
    out = np.empty((*low.shape[:-1], low.shape[-1] * 2), dtype=np.float32)
    out[..., 0::2] = (low + high) * inv_sqrt2
    out[..., 1::2] = (low - high) * inv_sqrt2
    return out


def _dwt1d_cdf53(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Biorthogonal CDF 5/3 lifting scheme (JPEG 2000 reversible-style transform)."""
    even = x[..., 0::2].astype(np.float32, copy=True)
    odd = x[..., 1::2].astype(np.float32, copy=True)
    n = even.shape[-1]

    # Predict step: d[i] = odd[i] - 0.5 * (even[i] + even[i+1])
    even_next = np.empty_like(even)
    even_next[..., :-1] = even[..., 1:]
    even_next[..., -1] = even[..., -1]
    high = odd - 0.5 * (even + even_next)

    # Update step: s[i] = even[i] + 0.25 * (d[i-1] + d[i])
    high_prev = np.empty_like(high)
    high_prev[..., 1:] = high[..., :-1]
    high_prev[..., 0] = high[..., 0]
    low = even + 0.25 * (high_prev + high)
    # L2 energy normalization (matches orthonormal Haar / JPEG 2000 subband energy)
    s2 = np.float32(np.sqrt(2.0))
    return low * s2, high / s2


def _idwt1d_cdf53(low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """Exact inverse CDF 5/3 lifting scheme with L2 denormalization."""
    s2 = np.float32(np.sqrt(2.0))
    low_u = low / s2
    high_u = high * s2

    high_prev = np.empty_like(high_u)
    high_prev[..., 1:] = high_u[..., :-1]
    high_prev[..., 0] = high_u[..., 0]
    even = low_u - 0.25 * (high_prev + high_u)

    even_next = np.empty_like(even)
    even_next[..., :-1] = even[..., 1:]
    even_next[..., -1] = even[..., -1]
    odd = high_u + 0.5 * (even + even_next)

    out = np.empty((*low.shape[:-1], low.shape[-1] * 2), dtype=np.float32)
    out[..., 0::2] = even
    out[..., 1::2] = odd
    return out


def _dwt2_single(arr: np.ndarray, wavelet: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    fn = _dwt1d_cdf53 if wavelet == "cdf53" else _dwt1d_haar
    lo_c, hi_c = fn(arr)
    ll, lh = fn(lo_c.T)
    hl, hh = fn(hi_c.T)
    return ll.T, lh.T, hl.T, hh.T


def _idwt2_single(
    ll: np.ndarray, lh: np.ndarray, hl: np.ndarray, hh: np.ndarray, wavelet: str
) -> np.ndarray:
    fn = _idwt1d_cdf53 if wavelet == "cdf53" else _idwt1d_haar
    lo_c = fn(ll.T, lh.T).T
    hi_c = fn(hl.T, hh.T).T
    return fn(lo_c, hi_c)


def dwt2_multilevel(channel: np.ndarray, levels: int = 3, wavelet: str = "cdf53") -> tuple[np.ndarray, int, int]:
    """Multi-level 2D DWT packed into a single (padded_h, padded_w) subband coefficient plane."""
    orig_h, orig_w = channel.shape
    mult = 1 << levels
    pad_h = (mult - orig_h % mult) % mult
    pad_w = (mult - orig_w % mult) % mult
    cur = np.pad(channel.astype(np.float32), ((0, pad_h), (0, pad_w)), mode="edge") if (pad_h or pad_w) else channel.astype(np.float32, copy=True)

    out = np.empty_like(cur)
    h, w = cur.shape
    sub = cur
    for _ in range(levels):
        ll, lh, hl, hh = _dwt2_single(sub, wavelet)
        hh_h, hh_w = ll.shape
        out[hh_h:h, :hh_w] = lh
        out[:hh_h, hh_w:w] = hl
        out[hh_h:h, hh_w:w] = hh
        sub = ll
        h, w = hh_h, hh_w
    out[:h, :w] = sub
    return out, orig_h, orig_w


def idwt2_multilevel(
    coeffs: np.ndarray, orig_h: int, orig_w: int, levels: int = 3, wavelet: str = "cdf53"
) -> np.ndarray:
    """Inverse multi-level 2D DWT restoring (orig_h, orig_w) float32 array."""
    ph, pw = coeffs.shape
    cur_h, cur_w = ph >> levels, pw >> levels
    sub = coeffs[:cur_h, :cur_w].astype(np.float32, copy=True)

    for _ in range(levels):
        lh = coeffs[cur_h : cur_h * 2, :cur_w]
        hl = coeffs[:cur_h, cur_w : cur_w * 2]
        hh = coeffs[cur_h : cur_h * 2, cur_w : cur_w * 2]
        sub = _idwt2_single(sub, lh, hl, hh, wavelet)
        cur_h *= 2
        cur_w *= 2

    return sub[:orig_h, :orig_w]


def deadzone_quantize(coeffs: np.ndarray, step: float) -> np.ndarray:
    """JPEG 2000-style dead-zone uniform scalar quantization -> int16."""
    if step <= 0:
        return np.rint(coeffs).astype(np.int16)
    return (np.sign(coeffs) * np.floor(np.abs(coeffs) / step)).astype(np.int16)


def deadzone_dequantize(q_coeffs: np.ndarray, step: float) -> np.ndarray:
    """Mid-point dead-zone reconstruction."""
    if step <= 0:
        return q_coeffs.astype(np.float32)
    qf = q_coeffs.astype(np.float32)
    nz = qf != 0
    out = np.zeros_like(qf)
    out[nz] = np.sign(qf[nz]) * (np.abs(qf[nz]) + 0.5) * step
    return out
