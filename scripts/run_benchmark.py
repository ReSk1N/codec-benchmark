"""Automated Rate-Distortion (JPEG vs. 2D Wavelet) & Vectorization Speedup Benchmark."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from codec.color import rgb_to_ycbcr_420
from codec.dct import BASE_QC, BASE_QY, block_dct_quantize, block_dct_quantize_loop, scale_quant_table
from codec.entropy import HAS_CPP_ENTROPY, encode_channel_blocks, encode_channel_blocks_py
from codec.io_utils import load_rgb_image
from codec.metrics import compute_bpp, compute_psnr, compute_ssim
from codec.pipeline import JpegCodec, WaveletCodec


def benchmark_dct_speedup(img_rgb: np.ndarray, repeats: int = 10) -> dict[str, float]:
    """Compare original nested-loop 8x8 DCT vs. vectorized batched NumPy DCT."""
    y, _, _ = rgb_to_ycbcr_420(img_rgb)

    # Warmup
    q_loop, _, _ = block_dct_quantize_loop(y, BASE_QY)
    q_vec, _, _ = block_dct_quantize(y, BASE_QY)
    max_diff = int(np.max(np.abs(q_loop - q_vec)))

    t0 = time.perf_counter()
    for _ in range(repeats):
        block_dct_quantize_loop(y, BASE_QY)
    loop_ms = (time.perf_counter() - t0) * 1000.0 / repeats

    t0 = time.perf_counter()
    for _ in range(repeats):
        block_dct_quantize(y, BASE_QY)
    vec_ms = (time.perf_counter() - t0) * 1000.0 / repeats

    return {
        "loop_ms": loop_ms,
        "vec_ms": vec_ms,
        "speedup": loop_ms / max(vec_ms, 1e-6),
        "max_quant_diff": float(max_diff),
    }


def benchmark_entropy_cpp_speedup(
    images: list[np.ndarray], qualities: list[int] = [50, 90]
) -> list[dict[str, float]]:
    """Compare pure-Python vs. C++17 pybind11 Huffman channel encoding across all Kodak images."""
    if not HAS_CPP_ENTROPY:
        return []
    rows = []
    for q in qualities:
        qy = scale_quant_table(BASE_QY, q)
        qc = scale_quant_table(BASE_QC, q)

        # Precompute quantized DCT blocks so we isolate pure entropy coding time
        channel_sets = []
        for img in images:
            y, cb, cr = rgb_to_ycbcr_420(img)
            yq, _, _ = block_dct_quantize(y, qy)
            cbq, _, _ = block_dct_quantize(cb, qc)
            crq, _, _ = block_dct_quantize(cr, qc)
            channel_sets.append((yq, cbq, crq))

        # Bit-exact verification across all images and all 3 channels
        bit_exact = True
        for yq, cbq, crq in channel_sets:
            for blk, ch in ((yq, "Y"), (cbq, "C"), (crq, "C")):
                if encode_channel_blocks(blk, ch, use_cpp=True) != encode_channel_blocks_py(blk, ch):
                    bit_exact = False
                    break

        t0 = time.perf_counter()
        for yq, cbq, crq in channel_sets:
            encode_channel_blocks_py(yq, "Y")
            encode_channel_blocks_py(cbq, "C")
            encode_channel_blocks_py(crq, "C")
        py_ms = (time.perf_counter() - t0) * 1000.0 / len(channel_sets)

        # Warmup C++
        encode_channel_blocks(channel_sets[0][0], "Y", use_cpp=True)
        repeats = 5
        t0 = time.perf_counter()
        for _ in range(repeats):
            for yq, cbq, crq in channel_sets:
                encode_channel_blocks(yq, "Y", use_cpp=True)
                encode_channel_blocks(cbq, "C", use_cpp=True)
                encode_channel_blocks(crq, "C", use_cpp=True)
        cpp_ms = (time.perf_counter() - t0) * 1000.0 / (len(channel_sets) * repeats)

        rows.append(
            {
                "quality": float(q),
                "py_ms": py_ms,
                "cpp_ms": cpp_ms,
                "speedup": py_ms / max(cpp_ms, 1e-6),
                "bit_exact": 1.0 if bit_exact else 0.0,
            }
        )
    return rows


def evaluate_jpeg(images: list[np.ndarray], qualities: list[int]) -> list[dict[str, float]]:
    codec = JpegCodec()
    rows = []
    for q in qualities:
        bpps, psnrs, ssims, enc_ms, dec_ms = [], [], [], [], []
        for img in images:
            h, w = img.shape[:2]
            t0 = time.perf_counter()
            blob = codec.encode_bytes(img, quality=q)
            enc_ms.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            recon = codec.decode_bytes(blob)
            dec_ms.append((time.perf_counter() - t0) * 1000.0)

            bpps.append(compute_bpp(len(blob), h, w))
            psnrs.append(compute_psnr(img, recon))
            ssims.append(compute_ssim(img, recon))
        rows.append(
            {
                "param": float(q),
                "bpp": float(np.mean(bpps)),
                "ratio": 24.0 / float(np.mean(bpps)),
                "psnr": float(np.mean(psnrs)),
                "ssim": float(np.mean(ssims)),
                "enc_ms": float(np.mean(enc_ms)),
                "dec_ms": float(np.mean(dec_ms)),
            }
        )
    return rows


def evaluate_wavelet(
    images: list[np.ndarray], steps: list[float], wavelet: str = "cdf53", levels: int = 3
) -> list[dict[str, float]]:
    codec = WaveletCodec(levels=levels, wavelet=wavelet)
    rows = []
    for step in steps:
        bpps, psnrs, ssims, enc_ms, dec_ms = [], [], [], [], []
        for img in images:
            h, w = img.shape[:2]
            t0 = time.perf_counter()
            blob = codec.encode_bytes(img, step=step)
            enc_ms.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            recon = codec.decode_bytes(blob)
            dec_ms.append((time.perf_counter() - t0) * 1000.0)

            bpps.append(compute_bpp(len(blob), h, w))
            psnrs.append(compute_psnr(img, recon))
            ssims.append(compute_ssim(img, recon))
        rows.append(
            {
                "param": float(step),
                "bpp": float(np.mean(bpps)),
                "ratio": 24.0 / float(np.mean(bpps)),
                "psnr": float(np.mean(psnrs)),
                "ssim": float(np.mean(ssims)),
                "enc_ms": float(np.mean(enc_ms)),
                "dec_ms": float(np.mean(dec_ms)),
            }
        )
    return rows


def format_report(
    dataset_name: str,
    n_images: int,
    shape_desc: str,
    speed: dict[str, float],
    entropy_rows: list[dict[str, float]],
    jpeg_rows: list[dict[str, float]],
    wav_rows: list[dict[str, float]],
) -> str:
    lines = [
        f"# Codec Benchmark Report ({dataset_name}, {n_images} images, {shape_desc})",
        "",
        "## 1. 8x8 DCT Vectorization Speedup (Luminance Channel)",
        "",
        "| Implementation | Avg Time (ms) | Speedup | Max Quant Diff |",
        "| :--- | ---: | ---: | ---: |",
        f"| Python Loop Baseline | {speed['loop_ms']:.2f} | 1.00x | 0 |",
        f"| Vectorized Batched NumPy (`einsum`) | {speed['vec_ms']:.2f} | **{speed['speedup']:.2f}x** | {int(speed['max_quant_diff'])} |",
    ]
    if entropy_rows:
        lines += [
            "",
            "## 2. C++17 (`pybind11`) Canonical Huffman Encoder Speedup (All 3 Channels, Avg over Dataset)",
            "",
            "| Quality (Q) | Python Encoder (ms) | C++17 `pybind11` (ms) | Speedup | Bit-Exact (`cpp == py`) |",
            "| ---: | ---: | ---: | ---: | :---: |",
        ]
        for r in entropy_rows:
            exact_str = "YES (100%)" if r["bit_exact"] >= 0.5 else "NO"
            lines.append(
                f"| {int(r['quality'])} | {r['py_ms']:.2f} | {r['cpp_ms']:.2f} | **{r['speedup']:.1f}x** | {exact_str} |"
            )

    lines += [
        "",
        "## 3. Baseline JPEG Codec (8x8 DCT + ITU-T T.81 Canonical Huffman, C++17 Accelerated Encode)",
        "",
        "| Quality (Q) | Avg bpp | Compression Ratio | PSNR (dB) | SSIM | Encode (ms) | Decode (ms) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in jpeg_rows:
        lines.append(
            f"| {int(r['param'])} | {r['bpp']:.3f} | {r['ratio']:.1f}x | "
            f"{r['psnr']:.2f} | {r['ssim']:.4f} | {r['enc_ms']:.1f} | {r['dec_ms']:.1f} |"
        )

    lines += [
        "",
        "## 4. Multi-Level 2D Wavelet Codec (3-Level CDF 5/3 Lifting + Dead-Zone Quant + zlib)",
        "",
        "| Quant Step | Avg bpp | Compression Ratio | PSNR (dB) | SSIM | Encode (ms) | Decode (ms) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in wav_rows:
        lines.append(
            f"| {r['param']:.1f} | {r['bpp']:.3f} | {r['ratio']:.1f}x | "
            f"{r['psnr']:.2f} | {r['ssim']:.4f} | {r['enc_ms']:.1f} | {r['dec_ms']:.1f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run JPEG vs. 2D Wavelet codec benchmarks.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path(r"D:\實習工作prep\projects\DISP\Pic\Kodak"),
        help="Directory of images or a single image file.",
    )
    parser.add_argument("--max-images", type=int, default=24, help="Max images to benchmark.")
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "results" / "benchmark_report.md",
        help="Output Markdown report path.",
    )
    args = parser.parse_args()

    if args.dataset.is_file():
        img_paths = [args.dataset]
        dataset_name = args.dataset.name
    else:
        exts = {".bmp", ".png", ".jpg", ".jpeg"}
        img_paths = sorted(p for p in args.dataset.iterdir() if p.suffix.lower() in exts)[: args.max_images]
        dataset_name = args.dataset.name

    if not img_paths:
        raise FileNotFoundError(f"No images found at {args.dataset}")

    images = [load_rgb_image(p) for p in img_paths]
    h, w = images[0].shape[:2]
    shape_desc = f"{w}x{h}"

    speed = benchmark_dct_speedup(images[0], repeats=15)
    entropy_rows = benchmark_entropy_cpp_speedup(images, qualities=[10, 50, 90])
    jpeg_rows = evaluate_jpeg(images, qualities=[10, 30, 50, 75, 90])
    wav_rows = evaluate_wavelet(images, steps=[40.0, 20.0, 12.0, 6.0, 3.0], wavelet="cdf53", levels=3)

    report = format_report(dataset_name, len(images), shape_desc, speed, entropy_rows, jpeg_rows, wav_rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report, encoding="utf-8")
    print(report)
    print(f"Saved report to: {args.out}")


if __name__ == "__main__":
    main()
