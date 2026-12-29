# codec-benchmark

Baseline JPEG (8x8 DCT + ITU-T T.81 canonical Huffman, with an optional C++17 pybind11 encoder) and 3-level 2D Wavelet (CDF 5/3 lifting and Haar) image codecs written from scratch in NumPy, benchmarked on the Kodak dataset.

## Overview
- `codec/color.py`: BT.601 RGB <-> YCbCr conversion, 4:2:0 chroma subsampling (handles odd dimensions), and vectorized bilinear upsampling.
- `codec/dct.py`: batched `np.einsum` 8x8 2D-DCT/IDCT (6.62x faster than the nested-loop reference, `max_diff = 0`) and IJG quality table scaling.
- `codec/entropy.py` & `cpp/entropy_cpp.cpp`: ITU-T T.81 Annex K canonical Huffman coding, binary bitstream packing, and binary trie decoding. The C++17 `pybind11` encoder uses a 64-bit bit writer, 256-entry lookup tables, and `py::gil_scoped_release` for a 25.2x-28.6x speedup (bit-exact with the Python reference).
- `codec/wavelet.py`: 3-level biorthogonal CDF 5/3 lifting (with L2 subband scaling) and Haar DWT, plus dead-zone uniform scalar quantization.
- `codec/pipeline.py` & `codec/metrics.py`: binary `.myjpg` / `.mywt` framing, PSNR, 11x11 Gaussian SSIM, and bpp.

## Usage
```bash
pip install -r requirements.txt

# Optional: build C++17 pybind11 Huffman encoder (falls back to pure Python if skipped)
cmake -S cpp -B cpp/build && cmake --build cpp/build

pytest tests/test_codec.py -v
python scripts/run_benchmark.py --dataset /path/to/Kodak
```

## Results (24 Kodak Images, 768x512)

### 8x8 DCT Vectorization (Luminance)
| Implementation | Avg Time (ms) | Speedup | Max Quant Diff |
| :--- | ---: | ---: | ---: |
| Python Loop Baseline | 25.97 | 1.00x | 0 |
| Batched NumPy (`einsum`) | 3.92 | 6.62x | 0 |

### C++17 (`pybind11`) Canonical Huffman Encoder (3 Channels Avg)
| Quality (Q) | Python (ms) | C++17 (ms) | Speedup | Bit-Exact (`cpp == py`) |
| ---: | ---: | ---: | ---: | :---: |
| 10 | 32.59 | 1.14 | 28.6x | YES |
| 50 | 45.70 | 1.79 | 25.6x | YES |
| 90 | 73.89 | 2.93 | 25.2x | YES |

### Baseline JPEG (8x8 DCT + Canonical Huffman, C++17 Encode)
| Quality (Q) | Avg bpp | Compression Ratio | PSNR (dB) | SSIM | Encode (ms) | Decode (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 0.306 | 78.5x | 28.07 | 0.7707 | 14.3 | 48.3 |
| 30 | 0.618 | 38.8x | 31.66 | 0.8801 | 13.7 | 58.8 |
| 50 | 0.844 | 28.4x | 33.41 | 0.9129 | 14.1 | 68.2 |
| 75 | 1.262 | 19.0x | 36.05 | 0.9450 | 14.1 | 82.0 |
| 90 | 2.132 | 11.3x | 40.44 | 0.9739 | 14.9 | 110.6 |

With the C++17 encoder enabled, end-to-end JPEG encode time drops from 52.1 ms to 14.1 ms at Q=50, and from 76.4 ms to 14.9 ms at Q=90.

### 3-Level 2D Wavelet (CDF 5/3 Lifting + Dead-Zone Quant + zlib)
| Quant Step | Avg bpp | Compression Ratio | PSNR (dB) | SSIM | Encode (ms) | Decode (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 40.0 | 0.559 | 42.9x | 29.98 | 0.8191 | 28.0 | 20.7 |
| 20.0 | 1.059 | 22.7x | 33.48 | 0.8975 | 32.5 | 20.9 |
| 12.0 | 1.586 | 15.1x | 36.42 | 0.9378 | 38.7 | 22.1 |
| 6.0 | 2.530 | 9.5x | 40.81 | 0.9702 | 50.1 | 23.0 |
| 3.0 | 3.779 | 6.4x | 45.60 | 0.9873 | 64.9 | 24.3 |

Full report: `results/benchmark_report.md`.
