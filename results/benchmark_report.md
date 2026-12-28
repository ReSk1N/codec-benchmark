# Codec Benchmark Report (Kodak, 24 images, 768x512)

## 1. 8x8 DCT Vectorization Speedup (Luminance Channel)

| Implementation | Avg Time (ms) | Speedup | Max Quant Diff |
| :--- | ---: | ---: | ---: |
| Python Loop Baseline | 25.97 | 1.00x | 0 |
| Vectorized Batched NumPy (`einsum`) | 3.92 | **6.62x** | 0 |

## 2. C++17 (`pybind11`) Canonical Huffman Encoder Speedup (All 3 Channels, Avg over Dataset)

| Quality (Q) | Python Encoder (ms) | C++17 `pybind11` (ms) | Speedup | Bit-Exact (`cpp == py`) |
| ---: | ---: | ---: | ---: | :---: |
| 10 | 32.59 | 1.14 | **28.6x** | YES (100%) |
| 50 | 45.70 | 1.79 | **25.6x** | YES (100%) |
| 90 | 73.89 | 2.93 | **25.2x** | YES (100%) |

## 3. Baseline JPEG Codec (8x8 DCT + ITU-T T.81 Canonical Huffman, C++17 Accelerated Encode)

| Quality (Q) | Avg bpp | Compression Ratio | PSNR (dB) | SSIM | Encode (ms) | Decode (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 0.306 | 78.5x | 28.07 | 0.7707 | 14.3 | 48.3 |
| 30 | 0.618 | 38.8x | 31.66 | 0.8801 | 13.7 | 58.8 |
| 50 | 0.844 | 28.4x | 33.41 | 0.9129 | 14.1 | 68.2 |
| 75 | 1.262 | 19.0x | 36.05 | 0.9450 | 14.1 | 82.0 |
| 90 | 2.132 | 11.3x | 40.44 | 0.9739 | 14.9 | 110.6 |

## 4. Multi-Level 2D Wavelet Codec (3-Level CDF 5/3 Lifting + Dead-Zone Quant + zlib)

| Quant Step | Avg bpp | Compression Ratio | PSNR (dB) | SSIM | Encode (ms) | Decode (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 40.0 | 0.559 | 42.9x | 29.98 | 0.8191 | 28.0 | 20.7 |
| 20.0 | 1.059 | 22.7x | 33.48 | 0.8975 | 32.5 | 20.9 |
| 12.0 | 1.586 | 15.1x | 36.42 | 0.9378 | 38.7 | 22.1 |
| 6.0 | 2.530 | 9.5x | 40.81 | 0.9702 | 50.1 | 23.0 |
| 3.0 | 3.779 | 6.4x | 45.60 | 0.9873 | 64.9 | 24.3 |
