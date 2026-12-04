# JPEG & 2D Wavelet Image Codec Benchmark Suite

Modular, end-to-end **Baseline JPEG (8x8 DCT + ITU-T T.81 Canonical Huffman)** and **Multi-Level 2D Wavelet (CDF 5/3 Lifting & Haar)** image codecs written from scratch in vectorized Python/NumPy with compact binary bitstreams, unit tests, and automated Rate-Distortion (RD) + latency benchmarks on the Kodak dataset.

## Highlights
- **Vectorized Signal Processing**: Replaces nested block loops with batched `np.einsum` 8x8 2D-DCT/IDCT and vectorized bilinear 4:2:0 chroma upsampling.
- **Standards-Compliant Binary Bitstream**: Packs variable-length ITU-T T.81 Annex K canonical Huffman codes directly into compact `.myjpg` bytes with a binary trie decoder (zero ASCII bitstrings).
- **DCT vs. Wavelet RD Analysis**: Implements 3-level biorthogonal **CDF 5/3** lifting & **Haar** DWT with dead-zone scalar quantization for direct PSNR / SSIM vs. bpp comparison.
- **Verified Correctness**: `pytest` suite enforces bit-exact quantized-domain Huffman round-trip, odd-dimension 4:2:0 handling, and near-lossless DWT reconstruction (`max_err < 1e-3`).

## Quickstart
```bash
pip install -r requirements.txt
pytest tests/test_codec.py -v
python scripts/run_benchmark.py --dataset /path/to/Kodak
```

## Benchmark Results (All 24 Kodak Images, 768x512)

### 8x8 DCT Vectorization Speedup (Luminance)
| Implementation | Avg Time (ms) | Speedup | Max Quant Diff |
| :--- | ---: | ---: | ---: |
| Python Loop Baseline | 26.71 | 1.00x | 0 |
| Vectorized Batched NumPy (`einsum`) | 4.41 | **6.06x** | 0 |

### Baseline JPEG (8x8 DCT + ITU-T T.81 Canonical Huffman)
| Quality (Q) | Avg bpp | Compression Ratio | PSNR (dB) | SSIM | Encode (ms) | Decode (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 0.306 | 78.5x | 28.07 | 0.7707 | 40.0 | 47.3 |
| 30 | 0.618 | 38.8x | 31.66 | 0.8801 | 47.2 | 58.4 |
| 50 | 0.844 | 28.4x | 33.41 | 0.9129 | 52.1 | 66.2 |
| 75 | 1.262 | 19.0x | 36.05 | 0.9450 | 61.4 | 79.4 |
| 90 | 2.132 | 11.3x | 40.44 | 0.9739 | 76.4 | 109.6 |

### Multi-Level 2D Wavelet (3-Level CDF 5/3 Lifting + Dead-Zone Quant + zlib)
| Quant Step | Avg bpp | Compression Ratio | PSNR (dB) | SSIM | Encode (ms) | Decode (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 40.0 | 0.548 | 43.8x | 29.98 | 0.8191 | 26.5 | 23.7 |
| 20.0 | 1.039 | 23.1x | 33.48 | 0.8975 | 27.7 | 24.0 |
| 12.0 | 1.555 | 15.4x | 36.42 | 0.9378 | 27.9 | 22.9 |
| 6.0 | 2.479 | 9.7x | 40.81 | 0.9702 | 32.0 | 24.2 |
| 3.0 | 3.697 | 6.5x | 45.60 | 0.9873 | 37.4 | 26.6 |

*(Full report saved to `results/benchmark_report.md`.)*
