"""Standards-compliant ITU-T T.81 canonical Huffman coding and binary bitstream I/O."""

from pathlib import Path
import sys
import numpy as np
from .dct import INV_ZIGZAG_INDEX, ZIGZAG_INDEX

# Optional C++17 pybind11 accelerator (automatic fallback to pure Python if unavailable).
_codec_cpp = None
try:
    from . import _codec_cpp as _cpp_mod  # type: ignore[attr-defined]
    _codec_cpp = _cpp_mod
except ImportError:
    _cpp_build_dir = Path(__file__).resolve().parents[1] / "cpp" / "build"
    if _cpp_build_dir.is_dir():
        _build_str = str(_cpp_build_dir)
        if _build_str not in sys.path:
            sys.path.insert(0, _build_str)
        try:
            import _codec_cpp as _cpp_mod  # type: ignore[import-not-found]
            _codec_cpp = _cpp_mod
        except ImportError:
            _codec_cpp = None

HAS_CPP_ENTROPY: bool = _codec_cpp is not None

# ITU-T T.81 Annex K standard canonical Huffman specifications (BITS[1..16], HUFFVAL)
_DC_LUMA_BITS = (0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0)
_DC_LUMA_VALS = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)

_DC_CHROMA_BITS = (0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0)
_DC_CHROMA_VALS = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)

_AC_LUMA_BITS = (0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 125)
_AC_LUMA_VALS = (
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12,
    0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
    0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xA1, 0x08,
    0x23, 0x42, 0xB1, 0xC1, 0x15, 0x52, 0xD1, 0xF0,
    0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0A, 0x16,
    0x17, 0x18, 0x19, 0x1A, 0x25, 0x26, 0x27, 0x28,
    0x29, 0x2A, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39,
    0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
    0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59,
    0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79,
    0x7A, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
    0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98,
    0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7,
    0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6,
    0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5,
    0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4,
    0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xE1, 0xE2,
    0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA,
    0xF1, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8,
    0xF9, 0xFA,
)

_AC_CHROMA_BITS = (0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 119)
_AC_CHROMA_VALS = (
    0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21,
    0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71,
    0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91,
    0xA1, 0xB1, 0xC1, 0x09, 0x23, 0x33, 0x52, 0xF0,
    0x15, 0x62, 0x72, 0xD1, 0x0A, 0x16, 0x24, 0x34,
    0xE1, 0x25, 0xF1, 0x17, 0x18, 0x19, 0x1A, 0x26,
    0x27, 0x28, 0x29, 0x2A, 0x35, 0x36, 0x37, 0x38,
    0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
    0x49, 0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58,
    0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
    0x69, 0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78,
    0x79, 0x7A, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
    0x88, 0x89, 0x8A, 0x92, 0x93, 0x94, 0x95, 0x96,
    0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5,
    0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4,
    0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3,
    0xC4, 0xC5, 0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2,
    0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA,
    0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9,
    0xEA, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8,
    0xF9, 0xFA,
)


class HuffmanTable:
    """Canonical prefix-free Huffman encoder table + binary trie decoder."""

    def __init__(self, bits: tuple[int, ...], vals: tuple[int, ...]) -> None:
        self.encode_map: dict[int, tuple[int, int]] = {}  # sym -> (code_int, nbits)
        # Flat binary trie: node -> [left_0, right_1] or leaf int symbol
        self.root: list = [None, None]

        code = 0
        idx = 0
        for length in range(1, 17):
            count = bits[length - 1]
            for _ in range(count):
                sym = vals[idx]
                idx += 1
                self.encode_map[sym] = (code, length)
                self._insert_trie(code, length, sym)
                code += 1
            code <<= 1

    def _insert_trie(self, code: int, length: int, sym: int) -> None:
        node = self.root
        for shift in range(length - 1, 0, -1):
            bit = (code >> shift) & 1
            nxt = node[bit]
            if nxt is None:
                nxt = [None, None]
                node[bit] = nxt
            node = nxt
        leaf_bit = code & 1
        if node[leaf_bit] is not None:
            raise ValueError("Prefix collision in Huffman table")
        node[leaf_bit] = sym


DC_LUMA = HuffmanTable(_DC_LUMA_BITS, _DC_LUMA_VALS)
DC_CHROMA = HuffmanTable(_DC_CHROMA_BITS, _DC_CHROMA_VALS)
AC_LUMA = HuffmanTable(_AC_LUMA_BITS, _AC_LUMA_VALS)
AC_CHROMA = HuffmanTable(_AC_CHROMA_BITS, _AC_CHROMA_VALS)


class BitWriter:
    """Packs variable-length bit codes directly into compact bytes."""

    def __init__(self) -> None:
        self._buf = bytearray()
        self._acc = 0
        self._nbits = 0

    def write_bits(self, value: int, nbits: int) -> None:
        if nbits == 0:
            return
        self._acc = (self._acc << nbits) | (value & ((1 << nbits) - 1))
        self._nbits += nbits
        while self._nbits >= 8:
            self._nbits -= 8
            self._buf.append((self._acc >> self._nbits) & 0xFF)
        self._acc &= (1 << self._nbits) - 1

    def finish(self) -> tuple[bytes, int]:
        """Flush trailing bits with 0-padding. Returns (packed_bytes, pad_bits)."""
        pad = 0
        if self._nbits > 0:
            pad = 8 - self._nbits
            self._buf.append((self._acc << pad) & 0xFF)
            self._acc = 0
            self._nbits = 0
        return bytes(self._buf), pad


class BitReader:
    """Fast streaming bit reader and Huffman trie decoder over packed bytes."""

    def __init__(self, data: bytes) -> None:
        self._data = data
        self._byte_pos = 0
        self._acc = 0
        self._nbits = 0

    def _refill(self) -> None:
        if self._byte_pos >= len(self._data):
            raise EOFError("Unexpected end of bitstream")
        self._acc = (self._acc << 8) | self._data[self._byte_pos]
        self._byte_pos += 1
        self._nbits += 8

    def read_bits(self, nbits: int) -> int:
        if nbits == 0:
            return 0
        while self._nbits < nbits:
            self._refill()
        self._nbits -= nbits
        return (self._acc >> self._nbits) & ((1 << nbits) - 1)

    def decode_huffman(self, table: HuffmanTable) -> int:
        node = table.root
        while True:
            if self._nbits == 0:
                self._refill()
            self._nbits -= 1
            bit = (self._acc >> self._nbits) & 1
            nxt = node[bit]
            if isinstance(nxt, int):
                return nxt
            if nxt is None:
                raise ValueError("Invalid Huffman code in bitstream")
            node = nxt


def _encode_signed_amplitude(val: int) -> tuple[int, int]:
    """JPEG ITU-T T.81 category (size) and additional amplitude bits."""
    if val == 0:
        return 0, 0
    abs_v = abs(val)
    size = abs_v.bit_length()
    bits = val if val > 0 else ((1 << size) - 1 + val)
    return size, bits


def _decode_signed_amplitude(size: int, bits: int) -> int:
    if size == 0:
        return 0
    if bits < (1 << (size - 1)):
        return bits - ((1 << size) - 1)
    return bits


def encode_channel_blocks_py(quant_blocks: np.ndarray, ch_type: str) -> bytes:
    """Pure-Python reference encoder for (bh, bw, 8, 8) int16 quantized DCT blocks."""
    dc_map = (DC_LUMA if ch_type == "Y" else DC_CHROMA).encode_map
    ac_map = (AC_LUMA if ch_type == "Y" else AC_CHROMA).encode_map

    eob_code, eob_len = ac_map[0x00]
    zrl_code, zrl_len = ac_map[0xF0]

    # Convert once to Python lists to avoid per-element NumPy scalar indexing overhead
    rows = quant_blocks.reshape(-1, 64)[:, ZIGZAG_INDEX].tolist()

    buf = bytearray()
    acc = 0
    nbits = 0
    prev_dc = 0

    for blk in rows:
        # 1. DC differential encoding
        dc_val = blk[0]
        diff = dc_val - prev_dc
        if diff > 2047:
            diff = 2047
        elif diff < -2047:
            diff = -2047
        prev_dc += diff

        if diff == 0:
            cat, amp_bits = 0, 0
        else:
            cat = (-diff if diff < 0 else diff).bit_length()
            amp_bits = diff if diff > 0 else ((1 << cat) - 1 + diff)

        code, clen = dc_map[cat]
        acc = (acc << clen) | code
        nbits += clen
        if cat:
            acc = (acc << cat) | (amp_bits & ((1 << cat) - 1))
            nbits += cat
        while nbits >= 8:
            nbits -= 8
            buf.append((acc >> nbits) & 0xFF)
        acc &= (1 << nbits) - 1

        # 2. AC Run-Length + Huffman encoding
        run = 0
        for idx in range(1, 64):
            val = blk[idx]
            if val == 0:
                run += 1
            else:
                if val > 1023:
                    val = 1023
                elif val < -1023:
                    val = -1023
                while run >= 16:
                    acc = (acc << zrl_len) | zrl_code
                    nbits += zrl_len
                    run -= 16
                    while nbits >= 8:
                        nbits -= 8
                        buf.append((acc >> nbits) & 0xFF)
                    acc &= (1 << nbits) - 1
                size = (-val if val < 0 else val).bit_length()
                abits = val if val > 0 else ((1 << size) - 1 + val)
                ac_code, ac_len = ac_map[(run << 4) | size]
                acc = (acc << ac_len) | ac_code
                nbits += ac_len
                acc = (acc << size) | (abits & ((1 << size) - 1))
                nbits += size
                while nbits >= 8:
                    nbits -= 8
                    buf.append((acc >> nbits) & 0xFF)
                acc &= (1 << nbits) - 1
                run = 0
        if run > 0:
            acc = (acc << eob_len) | eob_code
            nbits += eob_len
            while nbits >= 8:
                nbits -= 8
                buf.append((acc >> nbits) & 0xFF)
            acc &= (1 << nbits) - 1

    if nbits > 0:
        buf.append((acc << (8 - nbits)) & 0xFF)
    return bytes(buf)


def encode_channel_blocks(quant_blocks: np.ndarray, ch_type: str, use_cpp: bool = True) -> bytes:
    """Encode (bh, bw, 8, 8) int16 quantized DCT blocks (uses C++17 pybind11 when available)."""
    if use_cpp and _codec_cpp is not None:
        return _codec_cpp.encode_channel_blocks(quant_blocks, ch_type)
    return encode_channel_blocks_py(quant_blocks, ch_type)


def decode_channel_blocks(data: bytes, bh: int, bw: int, ch_type: str) -> np.ndarray:
    """Decode binary Huffman stream back to (bh, bw, 8, 8) int16 quantized DCT blocks."""
    dc_root = (DC_LUMA if ch_type == "Y" else DC_CHROMA).root
    ac_root = (AC_LUMA if ch_type == "Y" else AC_CHROMA).root

    n_blocks = bh * bw
    rows: list[list[int]] = []
    byte_pos = 0
    data_len = len(data)
    acc = 0
    nbits = 0
    prev_dc = 0

    for _ in range(n_blocks):
        blk = [0] * 64

        # 1. Decode DC category
        node = dc_root
        while True:
            if nbits == 0:
                if byte_pos >= data_len:
                    raise EOFError("Unexpected end of DC bitstream")
                acc = data[byte_pos]
                byte_pos += 1
                nbits = 8
            nbits -= 1
            nxt = node[(acc >> nbits) & 1]
            if type(nxt) is int:
                cat = nxt
                break
            if nxt is None:
                raise ValueError("Invalid DC Huffman code")
            node = nxt

        if cat:
            while nbits < cat:
                if byte_pos >= data_len:
                    raise EOFError("Unexpected end of DC amplitude bits")
                acc = (acc << 8) | data[byte_pos]
                byte_pos += 1
                nbits += 8
            nbits -= cat
            bits = (acc >> nbits) & ((1 << cat) - 1)
            acc &= (1 << nbits) - 1
            diff = bits if bits >= (1 << (cat - 1)) else bits - ((1 << cat) - 1)
            prev_dc += diff
        blk[0] = prev_dc

        # 2. Decode AC coefficients
        idx = 1
        while idx < 64:
            node = ac_root
            while True:
                if nbits == 0:
                    if byte_pos >= data_len:
                        raise EOFError("Unexpected end of AC bitstream")
                    acc = data[byte_pos]
                    byte_pos += 1
                    nbits = 8
                nbits -= 1
                nxt = node[(acc >> nbits) & 1]
                if type(nxt) is int:
                    sym = nxt
                    break
                if nxt is None:
                    raise ValueError("Invalid AC Huffman code")
                node = nxt

            if sym == 0x00:  # EOB
                break
            if sym == 0xF0:  # ZRL
                idx += 16
                continue
            run = sym >> 4
            size = sym & 0x0F
            idx += run
            if idx >= 64:
                raise ValueError("AC coefficient index exceeded block bounds")
            while nbits < size:
                if byte_pos >= data_len:
                    raise EOFError("Unexpected end of AC amplitude bits")
                acc = (acc << 8) | data[byte_pos]
                byte_pos += 1
                nbits += 8
            nbits -= size
            bits = (acc >> nbits) & ((1 << size) - 1)
            acc &= (1 << nbits) - 1
            blk[idx] = bits if bits >= (1 << (size - 1)) else bits - ((1 << size) - 1)
            idx += 1

        rows.append(blk)

    flat_zz = np.asarray(rows, dtype=np.int16)
    unzigzag = flat_zz[:, INV_ZIGZAG_INDEX]
    return unzigzag.reshape(bh, bw, 8, 8)
