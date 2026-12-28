# JPEG & 2D Wavelet Image Codec Benchmark Suite

Modular, end-to-end **Baseline JPEG (8x8 DCT + ITU-T T.81 Canonical Huffman with C++17 `pybind11` acceleration)** and **Multi-Level 2D Wavelet (CDF 5/3 Lifting & Haar)** image codecs written from scratch with compact binary bitstreams, unit tests, and automated Rate-Distortion (RD) + latency benchmarks on the Kodak dataset.

## Highlights
- **C++17 (`pybind11`) Huffman Entropy Accelerator**: Ports ITU-T T.81 canonical Huffman + RLE + DPCM bit-packing to C++17 (`cpp/entropy_cpp.cpp`) using a `uint64_t` `BitWriter`, `std::array<HuffCode, 256>` O(1) lookup tables, zero-copy `int16_t` NumPy buffers, and `py::gil_scoped_release` — delivering **25.2x–28.6x** faster entropy encoding (**100% bit-exact** with Python fallback).
- **Vectorized Signal Processing**: Replaces nested block loops with batched `np.einsum` 8x8 2D-DCT/IDCT (**6.62x** speedup, `max_diff = 0`) and vectorized bilinear 4:2:0 chroma upsampling.
- **Standards-Compliant Binary Bitstream**: Packs variable-length ITU-T T.81 Annex K canonical Huffman codes directly into compact `.myjpg` bytes with a binary trie decoder (zero ASCII bitstrings).
- **DCT vs. Wavelet RD Analysis**: Implements 3-level biorthogonal **CDF 5/3** lifting & **Haar** DWT with dead-zone scalar quantization for direct PSNR / SSIM vs. bpp comparison.
- **Verified Correctness**: 15/15 passing `pytest` tests enforcing bit-exact C++17 vs. Python Huffman equivalence (`cpp_bytes == py_bytes`, including DC/AC clamp & multi-ZRL edge cases), odd-dimension 4:2:0 handling, and near-lossless DWT reconstruction (`max_err < 1e-3`).

## Quickstart
```bash
pip install -r requirements.txt

# Optional: build C++17 pybind11 Huffman accelerator (falls back to pure Python if omitted)
cmake -S cpp -B cpp/build && cmake --build cpp/build

pytest tests/test_codec.py -v
python scripts/run_benchmark.py --dataset /path/to/Kodak
```

## Benchmark Results (All 24 Kodak Images, 768x512)

### 1. 8x8 DCT Vectorization Speedup (Luminance)
| Implementation | Avg Time (ms) | Speedup | Max Quant Diff |
| :--- | ---: | ---: | ---: |
| Python Loop Baseline | 25.97 | 1.00x | 0 |
| Vectorized Batched NumPy (`einsum`) | 3.92 | **6.62x** | 0 |

### 2. C++17 (`pybind11`) Canonical Huffman Encoder Speedup (All 3 Channels, Avg over 24 Kodak Images)
| Quality (Q) | Python Encoder (ms) | C++17 `pybind11` (ms) | Speedup | Bit-Exact (`cpp == py`) |
| ---: | ---: | ---: | ---: | :---: |
| 10 | 32.59 | 1.14 | **28.6x** | YES (100%) |
| 50 | 45.70 | 1.79 | **25.6x** | YES (100%) |
| 90 | 73.89 | 2.93 | **25.2x** | YES (100%) |

### 3. Baseline JPEG (8x8 DCT + ITU-T T.81 Canonical Huffman, C++17 Accelerated Encode)
| Quality (Q) | Avg bpp | Compression Ratio | PSNR (dB) | SSIM | Encode (ms) | Decode (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 0.306 | 78.5x | 28.07 | 0.7707 | 14.3 | 48.3 |
| 30 | 0.618 | 38.8x | 31.66 | 0.8801 | 13.7 | 58.8 |
| 50 | 0.844 | 28.4x | 33.41 | 0.9129 | 14.1 | 68.2 |
| 75 | 1.262 | 19.0x | 36.05 | 0.9450 | 14.1 | 82.0 |
| 90 | 2.132 | 11.3x | 40.44 | 0.9739 | 14.9 | 110.6 |

*(End-to-end JPEG encode dropped from 52.1 ms → **14.1 ms** at Q=50 and 76.4 ms → **14.9 ms** at Q=90 with C++17 acceleration.)*

### 4. Multi-Level 2D Wavelet (3-Level CDF 5/3 Lifting + Dead-Zone Quant + zlib)
| Quant Step | Avg bpp | Compression Ratio | PSNR (dB) | SSIM | Encode (ms) | Decode (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 40.0 | 0.559 | 42.9x | 29.98 | 0.8191 | 28.0 | 20.7 |
| 20.0 | 1.059 | 22.7x | 33.48 | 0.8975 | 32.5 | 20.9 |
| 12.0 | 1.586 | 15.1x | 36.42 | 0.9378 | 38.7 | 22.1 |
| 6.0 | 2.530 | 9.5x | 40.81 | 0.9702 | 50.1 | 23.0 |
| 3.0 | 3.779 | 6.4x | 45.60 | 0.9873 | 64.9 | 24.3 |

*(Full report saved to `results/benchmark_report.md`.)*
