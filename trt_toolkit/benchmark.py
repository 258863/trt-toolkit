"""
Performance benchmark: compare ORT CUDA, ORT TRT, and native TRT backends.
"""
import os
import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


def benchmark_backends(
    onnx_path: str,
    images: np.ndarray,
    labels: Optional[np.ndarray] = None,
    engine_path: Optional[str] = None,
    warmup: int = 3,
) -> dict:
    """
    Run benchmarks across all available backends.

    Args:
        onnx_path: Path to FP32 ONNX model.
        images: numpy array (N, C, H, W) for batch=1 testing.
        labels: optional ground truth labels.
        engine_path: path to pre-built TRT engine (optional).
        warmup: warmup iterations.

    Returns:
        Dict mapping backend name to benchmark results.
    """
    results = {}

    # Backend 1: ORT CUDA FP32
    try:
        from trt_toolkit.ort_inference import ORTInference
        logger.info("Benchmarking ORT CUDA FP32...")
        ort_cuda = ORTInference(onnx_path, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        results["ORT CUDA FP32"] = ort_cuda.benchmark(images, labels, warmup=warmup)
        del ort_cuda
    except Exception as e:
        logger.warning("ORT CUDA FP32 skipped: %s", e)

    # Backend 2: ORT TRT FP16
    try:
        from trt_toolkit.ort_inference import ORTInference
        logger.info("Benchmarking ORT TRT FP16...")
        ort_trt = ORTInference(
            onnx_path,
            providers=["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"],
            trt_fp16=True,
        )
        results["ORT TRT FP16"] = ort_trt.benchmark(images, labels, warmup=warmup)
        del ort_trt
    except Exception as e:
        logger.warning("ORT TRT FP16 skipped: %s", e)

    # Backend 3: Native TRT FP16
    if engine_path and os.path.exists(engine_path):
        try:
            from trt_toolkit.inference import TRTInference
            logger.info("Benchmarking Native TRT FP16...")
            trt = TRTInference(engine_path)
            results["Native TRT FP16"] = trt.benchmark(images, labels, warmup=warmup)
            del trt
        except Exception as e:
            logger.warning("Native TRT FP16 skipped: %s", e)
    else:
        logger.info("Native TRT skipped: engine not found at %s", engine_path)

    return results


def print_benchmark_table(results: dict):
    """Print a formatted benchmark comparison table."""
    if not results:
        print("No benchmark results to display.")
        return

    print(f"\n{'Backend':<20s} {'ms/img':>8s} {'Speed(i/s)':>11s} {'Acc(%)':>7s}")
    print("-" * 50)

    base_speed = next(iter(results.values())).get("fps", 1)
    for name, data in results.items():
        speed = data.get("fps", 0)
        latency = data.get("latency_ms", 0)
        acc = data.get("acc", 0)
        print(f"{name:<20s} {latency:8.2f} {speed:11.1f} {acc:7.1f}")

    print("-" * 50)
    ref = next(iter(results.values()))
    ref_speed = ref.get("fps", 1)
    print(f"\nSpeedup vs {next(iter(results))}:")
    for name, data in results.items():
        ratio = data.get("fps", 0) / ref_speed
        print(f"  {name}: {ratio:.2f}x")
