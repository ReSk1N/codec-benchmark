// C++17 pybind11 accelerated ITU-T T.81 canonical Huffman encoder for codec-benchmark.
// Bit-exact match with codec/entropy.py::encode_channel_blocks_py.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace py = pybind11;

namespace {

// Standard 8x8 JPEG zigzag scan order (maps zigzag index 0..63 -> flat row-major index 0..63).
constexpr std::array<uint8_t, 64> kZigZag = {
     0,  1,  8, 16,  9,  2,  3, 10, 17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
};

// ITU-T T.81 Annex K standard canonical Huffman specifications (BITS[1..16], HUFFVAL).
constexpr std::array<uint8_t, 16> kDcLumaBits = {
    0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0
};
constexpr std::array<uint8_t, 12> kDcLumaVals = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11
};

constexpr std::array<uint8_t, 16> kDcChromaBits = {
    0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0
};
constexpr std::array<uint8_t, 12> kDcChromaVals = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11
};

constexpr std::array<uint8_t, 16> kAcLumaBits = {
    0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 125
};
constexpr std::array<uint8_t, 162> kAcLumaVals = {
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
};

constexpr std::array<uint8_t, 16> kAcChromaBits = {
    0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 119
};
constexpr std::array<uint8_t, 162> kAcChromaVals = {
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
};

// One canonical Huffman codeword entry: O(1) lookup by 8-bit symbol (no hash map!).
struct HuffCode {
    uint16_t code = 0;
    uint8_t length = 0;
};

using HuffTable = std::array<HuffCode, 256>;

template <size_t N>
HuffTable build_canonical_table(const std::array<uint8_t, 16>& bits,
                                const std::array<uint8_t, N>& vals) {
    HuffTable table{};
    uint32_t code = 0;
    size_t idx = 0;
    for (int length = 1; length <= 16; ++length) {
        const uint8_t count = bits[static_cast<size_t>(length - 1)];
        for (uint8_t i = 0; i < count; ++i) {
            const uint8_t sym = vals[idx++];
            table[sym] = HuffCode{static_cast<uint16_t>(code), static_cast<uint8_t>(length)};
            ++code;
        }
        code <<= 1;
    }
    return table;
}

struct AllHuffTables {
    HuffTable dc_luma;
    HuffTable dc_chroma;
    HuffTable ac_luma;
    HuffTable ac_chroma;

    AllHuffTables()
        : dc_luma(build_canonical_table(kDcLumaBits, kDcLumaVals)),
          dc_chroma(build_canonical_table(kDcChromaBits, kDcChromaVals)),
          ac_luma(build_canonical_table(kAcLumaBits, kAcLumaVals)),
          ac_chroma(build_canonical_table(kAcChromaBits, kAcChromaVals)) {}
};

const AllHuffTables& get_tables() {
    // Thread-safe lazy initialization (C++11+ magic static).
    static const AllHuffTables kTables;
    return kTables;
}

// Portable branchless-style bit length for unsigned values in [0, 2047].
inline int bit_length_u16(uint32_t v) noexcept {
    int n = 0;
    if (v >= 256u) { v >>= 8; n += 8; }
    if (v >= 16u)  { v >>= 4; n += 4; }
    if (v >= 4u)   { v >>= 2; n += 2; }
    if (v >= 2u)   { v >>= 1; n += 1; }
    return n + static_cast<int>(v);
}

// Fast 64-bit MSB-first bitstream writer.
// Keeps remaining bits (< 8) in the low bits of `acc_` and flushes full bytes into `buf_`.
class BitWriter {
public:
    explicit BitWriter(size_t reserve_bytes = 0) {
        if (reserve_bytes > 0) {
            buf_.reserve(reserve_bytes);
        }
    }

    inline void write_bits(uint32_t bits, int nbits) {
        if (nbits == 0) {
            return;
        }
        // Shift existing unread bits left and append the lowest `nbits` of `bits`.
        acc_ = (acc_ << nbits) | (static_cast<uint64_t>(bits) & ((uint64_t{1} << nbits) - 1u));
        nbits_ += nbits;

        // Flush complete bytes (MSB first) whenever >= 8 bits are buffered.
        while (nbits_ >= 8) {
            nbits_ -= 8;
            buf_.push_back(static_cast<uint8_t>((acc_ >> nbits_) & 0xFFu));
        }

        // Mask off already-flushed upper bits so acc_ only holds the leftover 0..7 bits.
        acc_ &= (uint64_t{1} << nbits_) - 1u;
    }

    // Pad any leftover 1..7 bits with trailing 0s to complete the final byte.
    void finish() {
        if (nbits_ > 0) {
            buf_.push_back(static_cast<uint8_t>((acc_ << (8 - nbits_)) & 0xFFu));
            acc_ = 0;
            nbits_ = 0;
        }
    }

    const std::vector<uint8_t>& data() const noexcept { return buf_; }

private:
    std::vector<uint8_t> buf_;
    uint64_t acc_ = 0;
    int nbits_ = 0;
};

}  // namespace

// Step 1 sanity helper: zero-copy inspection of (bh, bw, 8, 8) int16 NumPy array.
std::tuple<int64_t, int64_t> inspect_blocks(
    py::array_t<int16_t, py::array::c_style | py::array::forcecast> blocks) {
    py::buffer_info info = blocks.request();
    if (info.ndim != 4 || info.shape[2] != 8 || info.shape[3] != 8) {
        throw std::invalid_argument("Expected a 4D array of shape (bh, bw, 8, 8)");
    }

    const int64_t num_blocks = info.shape[0] * info.shape[1];
    const int64_t total_elems = num_blocks * 64;
    const int16_t* ptr = static_cast<const int16_t*>(info.ptr);

    int64_t nonzero = 0;
    for (int64_t i = 0; i < total_elems; ++i) {
        if (ptr[i] != 0) {
            ++nonzero;
        }
    }
    return {num_blocks, nonzero};
}

// Encode (bh, bw, 8, 8) int16 quantized DCT blocks into a compact ITU-T T.81 Huffman byte stream.
py::bytes encode_channel_blocks(
    py::array_t<int16_t, py::array::c_style | py::array::forcecast> blocks,
    const std::string& ch_type) {
    py::buffer_info info = blocks.request();
    if (info.ndim != 4 || info.shape[2] != 8 || info.shape[3] != 8) {
        throw std::invalid_argument("Expected a 4D array of shape (bh, bw, 8, 8)");
    }

    const int64_t num_blocks = info.shape[0] * info.shape[1];
    const int16_t* ptr = static_cast<const int16_t*>(info.ptr);
    const bool is_luma = (ch_type == "Y");

    const AllHuffTables& tables = get_tables();
    const HuffTable& dc_table = is_luma ? tables.dc_luma : tables.dc_chroma;
    const HuffTable& ac_table = is_luma ? tables.ac_luma : tables.ac_chroma;
    const HuffCode eob = ac_table[0x00];
    const HuffCode zrl = ac_table[0xF0];

    // Release the Python GIL during pure C++ computation (zero Python object access inside).
    BitWriter writer(static_cast<size_t>(num_blocks) * 8u);
    {
        py::gil_scoped_release release;

        int prev_dc = 0;
        for (int64_t b = 0; b < num_blocks; ++b) {
            const int16_t* blk = ptr + b * 64;

            // 1. DC differential encoding (DPCM)
            int diff = static_cast<int>(blk[kZigZag[0]]) - prev_dc;
            if (diff > 2047) {
                diff = 2047;
            } else if (diff < -2047) {
                diff = -2047;
            }
            prev_dc += diff;

            int cat = 0;
            uint32_t amp_bits = 0;
            if (diff != 0) {
                const uint32_t abs_d = static_cast<uint32_t>(diff < 0 ? -diff : diff);
                cat = bit_length_u16(abs_d);
                amp_bits = (diff > 0) ? static_cast<uint32_t>(diff)
                                      : static_cast<uint32_t>(((1 << cat) - 1) + diff);
            }
            const HuffCode dc_hc = dc_table[static_cast<size_t>(cat)];
            writer.write_bits(dc_hc.code, dc_hc.length);
            if (cat > 0) {
                writer.write_bits(amp_bits, cat);
            }

            // 2. AC Run-Length + Huffman encoding in zigzag order
            int run = 0;
            for (int idx = 1; idx < 64; ++idx) {
                int val = static_cast<int>(blk[kZigZag[static_cast<size_t>(idx)]]);
                if (val == 0) {
                    ++run;
                } else {
                    if (val > 1023) {
                        val = 1023;
                    } else if (val < -1023) {
                        val = -1023;
                    }
                    while (run >= 16) {
                        writer.write_bits(zrl.code, zrl.length);
                        run -= 16;
                    }
                    const uint32_t abs_v = static_cast<uint32_t>(val < 0 ? -val : val);
                    const int size = bit_length_u16(abs_v);
                    const uint32_t abits = (val > 0) ? static_cast<uint32_t>(val)
                                                     : static_cast<uint32_t>(((1 << size) - 1) + val);
                    const HuffCode ac_hc = ac_table[static_cast<size_t>((run << 4) | size)];
                    writer.write_bits(ac_hc.code, ac_hc.length);
                    writer.write_bits(abits, size);
                    run = 0;
                }
            }
            if (run > 0) {
                writer.write_bits(eob.code, eob.length);
            }
        }
        writer.finish();
    }

    const auto& out = writer.data();
    return py::bytes(reinterpret_cast<const char*>(out.data()), out.size());
}

PYBIND11_MODULE(_codec_cpp, m) {
    m.doc() = "C++17 accelerated ITU-T T.81 canonical Huffman entropy coding for codec-benchmark";
    m.def("inspect_blocks", &inspect_blocks,
          "Inspect a (bh, bw, 8, 8) int16 NumPy array and return (num_blocks, nonzero_count)");
    m.def("encode_channel_blocks", &encode_channel_blocks,
          py::arg("quant_blocks"), py::arg("ch_type"),
          "Encode (bh, bw, 8, 8) int16 quantized DCT blocks into a bit-exact Huffman byte stream");
}
