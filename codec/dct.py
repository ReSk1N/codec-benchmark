"""Vectorized 8x8 2D-DCT/IDCT, JPEG quality-factor scaling, and loop baseline."""

import numpy as np

# Standard ITU-T T.81 Annex K Luminance & Chrominance quantization tables (Q=50)
BASE_QY = np.array(
    [
        [16, 11, 10, 16, 24, 40, 51, 61],
        [12, 12, 14, 19, 26, 58, 60, 55],
        [14, 13, 16, 24, 40, 57, 69, 56],
        [14, 17, 22, 29, 51, 87, 80, 62],
        [18, 22, 37, 56, 68, 109, 103, 77],
        [24, 35, 55, 64, 81, 104, 113, 92],
        [49, 64, 78, 87, 103, 121, 120, 101],
        [72, 92, 95, 98, 112, 100, 103, 99],
    ],
    dtype=np.float32,
)

BASE_QC = np.array(
    [
        [17, 18, 24, 47, 99, 99, 99, 99],
        [18, 21, 26, 66, 99, 99, 99, 99],
        [24, 26, 56, 99, 99, 99, 99, 99],
        [47, 66, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
    ],
    dtype=np.float32,
)

ZIGZAG_INDEX = np.array(
    [
        0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5,
        12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
        35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
        58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
    ],
    dtype=np.int32,
)

INV_ZIGZAG_INDEX = np.argsort(ZIGZAG_INDEX).astype(np.int32)


def _build_dct_matrix() -> np.ndarray:
    u = np.arange(8, dtype=np.float32)[:, None]
    x = np.arange(8, dtype=np.float32)[None, :]
    c = np.cos(((2.0 * x + 1.0) * u * np.pi) / 16.0)
    c[0, :] *= 1.0 / np.sqrt(8.0)
    c[1:, :] *= 0.5
    return c.astype(np.float32)


DCT_MAT = _build_dct_matrix()
DCT_MAT_T = DCT_MAT.T.copy()


def scale_quant_table(base_q: np.ndarray, quality: int) -> np.ndarray:
    """Scale standard JPEG quantization table using IJG quality factor (1..100)."""
    q = int(np.clip(quality, 1, 100))
    scale = 5000.0 / q if q < 50 else 200.0 - 2.0 * q
    scaled = np.floor((base_q * scale + 50.0) / 100.0)
    return np.clip(scaled, 1.0, 255.0).astype(np.float32)


def block_dct_quantize(channel: np.ndarray, q_table: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Vectorized 8x8 block 2D-DCT and quantization -> int16 quantized blocks (bh, bw, 8, 8)."""
    orig_h, orig_w = channel.shape
    pad_h = (8 - orig_h % 8) % 8
    pad_w = (8 - orig_w % 8) % 8
    padded = np.pad(channel, ((0, pad_h), (0, pad_w)), mode="edge") if (pad_h or pad_w) else channel

    bh, bw = padded.shape[0] // 8, padded.shape[1] // 8
    blocks = padded.reshape(bh, 8, bw, 8).transpose(0, 2, 1, 3)  # (bh, bw, 8, 8)
    dct_blocks = np.einsum("ij,abjk,kl->abil", DCT_MAT, blocks, DCT_MAT_T, optimize=True)
    quant_blocks = np.rint(dct_blocks / q_table).astype(np.int16)
    return quant_blocks, orig_h, orig_w


def block_dequantize_idct(
    quant_blocks: np.ndarray, q_table: np.ndarray, orig_h: int, orig_w: int
) -> np.ndarray:
    """Vectorized 8x8 dequantization and 2D-IDCT back to (orig_h, orig_w) float32."""
    bh, bw = quant_blocks.shape[:2]
    dequant = quant_blocks.astype(np.float32) * q_table
    spatial = np.einsum("ij,abjk,kl->abil", DCT_MAT_T, dequant, DCT_MAT, optimize=True)
    restored = spatial.transpose(0, 2, 1, 3).reshape(bh * 8, bw * 8)
    return restored[:orig_h, :orig_w]


def block_dct_quantize_loop(channel: np.ndarray, q_table: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Reference Python nested-loop 8x8 DCT/quantization (for speedup benchmarking)."""
    orig_h, orig_w = channel.shape
    pad_h = (8 - orig_h % 8) % 8
    pad_w = (8 - orig_w % 8) % 8
    padded = np.pad(channel, ((0, pad_h), (0, pad_w)), mode="edge") if (pad_h or pad_w) else channel

    ph, pw = padded.shape
    bh, bw = ph // 8, pw // 8
    out = np.empty((bh, bw, 8, 8), dtype=np.int16)
    for bi in range(bh):
        for bj in range(bw):
            blk = padded[bi * 8 : (bi + 1) * 8, bj * 8 : (bj + 1) * 8]
            out[bi, bj] = np.rint((DCT_MAT @ blk @ DCT_MAT_T) / q_table).astype(np.int16)
    return out, orig_h, orig_w
