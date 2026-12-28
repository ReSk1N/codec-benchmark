"""Unit tests for JPEG (DCT + canonical Huffman) and 2D Wavelet (Haar & CDF 5/3) codecs."""

from pathlib import Path
import sys
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from codec.color import rgb_to_ycbcr_420, ycbcr_420_to_rgb
from codec.dct import BASE_QY, block_dct_quantize, block_dct_quantize_loop, scale_quant_table
from codec.entropy import (
    HAS_CPP_ENTROPY,
    decode_channel_blocks,
    encode_channel_blocks,
    encode_channel_blocks_py,
)
from codec.metrics import compute_psnr, compute_ssim
from codec.pipeline import JpegCodec, WaveletCodec
from codec.wavelet import dwt2_multilevel, idwt2_multilevel


def _synthetic_rgb(h: int, w: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = 128.0 + 70.0 * np.sin(xx / 9.0) * np.cos(yy / 11.0)
    g = 120.0 + 60.0 * np.cos((xx + yy) / 15.0)
    b = 110.0 + 50.0 * np.sin((xx - yy) / 13.0) + rng.normal(0, 4.0, (h, w))
    return np.clip(np.stack([r, g, b], axis=-1), 0, 255).astype(np.uint8)


@pytest.mark.parametrize("shape", [(64, 64), (73, 55), (128, 96)])
def test_ycbcr_420_roundtrip_even_and_odd(shape: tuple[int, int]) -> None:
    img = _synthetic_rgb(*shape)
    y, cb, cr = rgb_to_ycbcr_420(img)
    assert y.shape == shape
    assert cb.shape == ((shape[0] + 1) // 2, (shape[1] + 1) // 2)
    recon = ycbcr_420_to_rgb(y, cb, cr)
    assert recon.shape == img.shape
    assert compute_psnr(img, recon) > 35.0


def test_vectorized_dct_matches_loop_baseline() -> None:
    img = _synthetic_rgb(128, 128)
    y, _, _ = rgb_to_ycbcr_420(img)
    q_loop, _, _ = block_dct_quantize_loop(y, BASE_QY)
    q_vec, _, _ = block_dct_quantize(y, BASE_QY)
    np.testing.assert_array_equal(q_vec, q_loop)


@pytest.mark.parametrize("quality", [10, 50, 90])
def test_huffman_quantized_roundtrip_bit_exact(quality: int) -> None:
    img = _synthetic_rgb(96, 112)
    y, cb, _ = rgb_to_ycbcr_420(img)
    qy = scale_quant_table(BASE_QY, quality)
    yq, _, _ = block_dct_quantize(y, qy)
    packed = encode_channel_blocks(yq, "Y")
    decoded = decode_channel_blocks(packed, yq.shape[0], yq.shape[1], "Y")
    np.testing.assert_array_equal(decoded, yq)

    cbq, _, _ = block_dct_quantize(cb, qy)
    packed_c = encode_channel_blocks(cbq, "C")
    decoded_c = decode_channel_blocks(packed_c, cbq.shape[0], cbq.shape[1], "C")
    np.testing.assert_array_equal(decoded_c, cbq)


@pytest.mark.skipif(not HAS_CPP_ENTROPY, reason="C++17 _codec_cpp extension not built")
@pytest.mark.parametrize("quality", [10, 50, 90])
def test_cpp_huffman_matches_python_bit_exact(quality: int) -> None:
    """Verify C++17 pybind11 encoder produces bit-exact identical bytes to Python reference."""
    img = _synthetic_rgb(96, 112)
    y, cb, cr = rgb_to_ycbcr_420(img)
    qy = scale_quant_table(BASE_QY, quality)
    for ch, ch_type in ((y, "Y"), (cb, "C"), (cr, "C")):
        q_blocks, _, _ = block_dct_quantize(ch, qy)
        py_bytes = encode_channel_blocks_py(q_blocks, ch_type)
        cpp_bytes = encode_channel_blocks(q_blocks, ch_type, use_cpp=True)
        assert cpp_bytes == py_bytes


@pytest.mark.skipif(not HAS_CPP_ENTROPY, reason="C++17 _codec_cpp extension not built")
def test_cpp_huffman_edge_cases_bit_exact() -> None:
    """Verify C++17 encoder matches Python on all-zero, high-magnitude clamp, and ZRL-heavy blocks."""
    # 1. All-zero blocks (pure EOB)
    zeros = np.zeros((4, 4, 8, 8), dtype=np.int16)
    assert encode_channel_blocks(zeros, "Y", use_cpp=True) == encode_channel_blocks_py(zeros, "Y")

    # 2. Extreme DC/AC clamping (>2047 / >1023) & long zero runs triggering multiple ZRL (0xF0)
    edge = np.zeros((3, 3, 8, 8), dtype=np.int16)
    edge[0, 0, 0, 0] = 3000
    edge[0, 1, 0, 0] = -3000
    edge[0, 0, 7, 7] = 1500   # 62 preceding zeros -> 3x ZRL + AC clamp
    edge[1, 2, 7, 6] = -1500  # negative AC clamp after long run
    for ch_type in ("Y", "C"):
        assert encode_channel_blocks(edge, ch_type, use_cpp=True) == encode_channel_blocks_py(edge, ch_type)


def test_jpeg_codec_quality_monotonicity() -> None:
    img = _synthetic_rgb(128, 128)
    codec = JpegCodec()
    blob_low = codec.encode_bytes(img, quality=15)
    blob_high = codec.encode_bytes(img, quality=85)
    psnr_low = compute_psnr(img, codec.decode_bytes(blob_low))
    psnr_high = compute_psnr(img, codec.decode_bytes(blob_high))
    assert len(blob_high) > len(blob_low)
    assert psnr_high > psnr_low + 4.0


@pytest.mark.parametrize("wavelet", ["haar", "cdf53"])
def test_multilevel_dwt_near_lossless(wavelet: str) -> None:
    img = _synthetic_rgb(77, 91)
    y, _, _ = rgb_to_ycbcr_420(img)
    coeffs, oh, ow = dwt2_multilevel(y, levels=3, wavelet=wavelet)
    recon = idwt2_multilevel(coeffs, oh, ow, levels=3, wavelet=wavelet)
    max_err = float(np.max(np.abs(y - recon)))
    assert max_err < 1e-3


def test_wavelet_codec_roundtrip() -> None:
    img = _synthetic_rgb(128, 128)
    codec = WaveletCodec(levels=3, wavelet="cdf53")
    blob = codec.encode_bytes(img, step=8.0)
    recon = codec.decode_bytes(blob)
    assert recon.shape == img.shape
    assert compute_psnr(img, recon) > 33.0
    assert compute_ssim(img, recon) > 0.90
