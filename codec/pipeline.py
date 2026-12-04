"""High-level binary codecs: JpegCodec (8x8 DCT + Huffman) and WaveletCodec (2D DWT + zlib)."""

import struct
import zlib
import numpy as np

from .color import rgb_to_ycbcr_420, ycbcr_420_to_rgb
from .dct import (
    BASE_QC,
    BASE_QY,
    block_dct_quantize,
    block_dequantize_idct,
    scale_quant_table,
)
from .entropy import decode_channel_blocks, encode_channel_blocks
from .wavelet import deadzone_dequantize, deadzone_quantize, dwt2_multilevel, idwt2_multilevel

_JPEG_MAGIC = b"MYJP"
_JPEG_HDR = struct.Struct("!4sHHBIII")  # magic, H, W, Q, len_y, len_cb, len_cr

_DWT_MAGIC = b"MYWT"
_DWT_HDR = struct.Struct("!4sHHBBfIII")  # magic, H, W, levels, wav_id, step, len_y, len_cb, len_cr


class JpegCodec:
    """End-to-end Baseline JPEG Codec (YCbCr 4:2:0 -> 8x8 DCT -> Quantize -> Binary Huffman)."""

    def encode_bytes(self, img_rgb: np.ndarray, quality: int = 50) -> bytes:
        h, w = img_rgb.shape[:2]
        q = int(np.clip(quality, 1, 100))
        qy = scale_quant_table(BASE_QY, q)
        qc = scale_quant_table(BASE_QC, q)

        y, cb, cr = rgb_to_ycbcr_420(img_rgb)
        yq, _, _ = block_dct_quantize(y, qy)
        cbq, _, _ = block_dct_quantize(cb, qc)
        crq, _, _ = block_dct_quantize(cr, qc)

        by = encode_channel_blocks(yq, "Y")
        bcb = encode_channel_blocks(cbq, "C")
        bcr = encode_channel_blocks(crq, "C")

        hdr = _JPEG_HDR.pack(_JPEG_MAGIC, h, w, q, len(by), len(bcb), len(bcr))
        return hdr + by + bcb + bcr

    def decode_bytes(self, payload: bytes) -> np.ndarray:
        magic, h, w, q, ly, lcb, lcr = _JPEG_HDR.unpack_from(payload, 0)
        if magic != _JPEG_MAGIC:
            raise ValueError(f"Invalid MYJP header magic: {magic!r}")

        off = _JPEG_HDR.size
        by = payload[off : off + ly]
        off += ly
        bcb = payload[off : off + lcb]
        off += lcb
        bcr = payload[off : off + lcr]

        qy = scale_quant_table(BASE_QY, q)
        qc = scale_quant_table(BASE_QC, q)

        bh_y, bw_y = (h + 7) // 8, (w + 7) // 8
        ch_h, ch_w = (h + 1) // 2, (w + 1) // 2
        bh_c, bw_c = (ch_h + 7) // 8, (ch_w + 7) // 8

        yq = decode_channel_blocks(by, bh_y, bw_y, "Y")
        cbq = decode_channel_blocks(bcb, bh_c, bw_c, "C")
        crq = decode_channel_blocks(bcr, bh_c, bw_c, "C")

        y_rec = block_dequantize_idct(yq, qy, h, w)
        cb_rec = block_dequantize_idct(cbq, qc, ch_h, ch_w)
        cr_rec = block_dequantize_idct(crq, qc, ch_h, ch_w)
        return ycbcr_420_to_rgb(y_rec, cb_rec, cr_rec)


class WaveletCodec:
    """Multi-level 2D Wavelet Codec (YCbCr 4:2:0 -> CDF 5/3 or Haar DWT -> Deadzone Quant -> zlib)."""

    def __init__(self, levels: int = 3, wavelet: str = "cdf53") -> None:
        if wavelet not in ("cdf53", "haar"):
            raise ValueError("wavelet must be 'cdf53' or 'haar'")
        self.levels = levels
        self.wavelet = wavelet

    def encode_bytes(self, img_rgb: np.ndarray, step: float = 12.0) -> bytes:
        h, w = img_rgb.shape[:2]
        y, cb, cr = rgb_to_ycbcr_420(img_rgb)

        yc, _, _ = dwt2_multilevel(y, self.levels, self.wavelet)
        cbc, _, _ = dwt2_multilevel(cb, self.levels, self.wavelet)
        crc, _, _ = dwt2_multilevel(cr, self.levels, self.wavelet)

        # Slightly coarser step on chroma subbands (matches perceptual weighting)
        yq = deadzone_quantize(yc, step)
        cbq = deadzone_quantize(cbc, step * 1.5)
        crq = deadzone_quantize(crc, step * 1.5)

        by = zlib.compress(yq.tobytes(), level=6)
        bcb = zlib.compress(cbq.tobytes(), level=6)
        bcr = zlib.compress(crq.tobytes(), level=6)

        wav_id = 1 if self.wavelet == "cdf53" else 0
        hdr = _DWT_HDR.pack(_DWT_MAGIC, h, w, self.levels, wav_id, float(step), len(by), len(bcb), len(bcr))
        return hdr + by + bcb + bcr

    def decode_bytes(self, payload: bytes) -> np.ndarray:
        magic, h, w, levels, wav_id, step, ly, lcb, lcr = _DWT_HDR.unpack_from(payload, 0)
        if magic != _DWT_MAGIC:
            raise ValueError(f"Invalid MYWT header magic: {magic!r}")
        wavelet = "cdf53" if wav_id == 1 else "haar"

        off = _DWT_HDR.size
        by = payload[off : off + ly]
        off += ly
        bcb = payload[off : off + lcb]
        off += lcb
        bcr = payload[off : off + lcr]

        mult = 1 << levels
        py_h, py_w = h + (mult - h % mult) % mult, w + (mult - w % mult) % mult
        ch_h, ch_w = (h + 1) // 2, (w + 1) // 2
        pc_h, pc_w = ch_h + (mult - ch_h % mult) % mult, ch_w + (mult - ch_w % mult) % mult

        yq = np.frombuffer(zlib.decompress(by), dtype=np.int16).reshape(py_h, py_w)
        cbq = np.frombuffer(zlib.decompress(bcb), dtype=np.int16).reshape(pc_h, pc_w)
        crq = np.frombuffer(zlib.decompress(bcr), dtype=np.int16).reshape(pc_h, pc_w)

        y_rec = idwt2_multilevel(deadzone_dequantize(yq, step), h, w, levels, wavelet)
        cb_rec = idwt2_multilevel(deadzone_dequantize(cbq, step * 1.5), ch_h, ch_w, levels, wavelet)
        cr_rec = idwt2_multilevel(deadzone_dequantize(crq, step * 1.5), ch_h, ch_w, levels, wavelet)
        return ycbcr_420_to_rgb(y_rec, cb_rec, cr_rec)
