"""
ONNX Runtime inference with TensorRT execution provider.
"""
import os
import logging
from typing import Optional, List

import numpy as np
import onnxruntime as ort

logger = logging.getLogger(__name__)


class ORTInference:
    """ONNX Runtime inference wrapper with CUDA and TRT support."""

    def __init__(
        self,
        model_path: str,
        providers: Optional[List[str]] = None,
        trt_fp16: bool = False,
        trt_cache_path: Optional[str] = None,
    ):
        """
        Args:
            model_path: Path to ONNX model.
            providers: ORT execution providers (default: CUDA + CPU).
            trt_fp16: Enable FP16 for TensorrtExecutionProvider.
            trt_cache_path: Cache directory for TRT engines.
        """
        if providers is None:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

        opts = ort.SessionOptions()
        opts.log_severity_level = 3

        provider_options = None
        if trt_fp16 and "TensorrtExecutionProvider" in providers:
            if trt_cache_path is None:
                trt_cache_path = os.path.join(os.path.dirname(model_path), "trt_cache")
            provider_options = []
            for p in providers:
                if p == "TensorrtExecutionProvider":
                    provider_options.append({
                        "trt_fp16_enable": True,
                        "trt_engine_cache_enable": True,
                        "trt_engine_cache_path": trt_cache_path,
                    })
                else:
                    provider_options.append({})

        logger.info("Creating ORT session: %s (providers=%s)", model_path, providers)
        self.sess = ort.InferenceSession(
            model_path, providers=providers, sess_options=opts,
            provider_options=provider_options,
        )
        self.input_name = self.sess.get_inputs()[0].name
        self.output_name = self.sess.get_outputs()[0].name
        self.active_providers = self.sess.get_providers()
        self.need_fp16 = "float16" in self.sess.get_inputs()[0].type
        self.use_gpu = "CUDAExecutionProvider" in self.active_providers or \
                       "TensorrtExecutionProvider" in self.active_providers

        logger.info("Active providers: %s", self.active_providers)

    def infer(self, images: np.ndarray) -> np.ndarray:
        """
        Run inference on a batch of images.

        Uses IOBinding for GPU execution to avoid CPU-GPU copies.

        Args:
            images: numpy array of shape (N, C, H, W).

        Returns:
            numpy array of model output logits.
        """
        feed = images.astype(np.float16) if self.need_fp16 else images

        if self.use_gpu:
            binding = self.sess.io_binding()
            binding.bind_ortvalue_input(
                self.input_name,
                ort.OrtValue.ortvalue_from_numpy(feed, "cuda", 0),
            )
            binding.bind_output(self.output_name, "cuda", 0)
            self.sess.run_with_iobinding(binding)
            return binding.get_outputs()[0].numpy()
        else:
            return self.sess.run(None, {self.input_name: feed})[0]

    def infer_single(self, image: np.ndarray) -> np.ndarray:
        """Run inference on a single image (1, C, H, W)."""
        if image.ndim == 3:
            image = image[np.newaxis, ...]
        return self.infer(image)

    def benchmark(
        self,
        images: np.ndarray,
        labels: Optional[np.ndarray] = None,
        warmup: int = 3,
    ) -> dict:
        """
        Benchmark inference throughput and accuracy.

        Args:
            images: numpy array (N, C, H, W).
            labels: optional ground truth labels.
            warmup: number of warmup batches.

        Returns:
            Dict with fps, acc, total_time, vram.
        """
        import torch
        import time

        torch.cuda.empty_cache()
        torch.cuda.synchronize()

        mem_before = self._get_gpu_mem_mb()

        feed = images.astype(np.float16) if self.need_fp16 else images
        binding = self.sess.io_binding()

        for i in range(warmup):
            batch = feed[i : i + 1] if feed.shape[0] >= 1 else feed
            binding.bind_ortvalue_input(
                self.input_name,
                ort.OrtValue.ortvalue_from_numpy(batch, "cuda", 0),
            )
            binding.bind_output(self.output_name, "cuda", 0)
            self.sess.run_with_iobinding(binding)
        torch.cuda.synchronize()

        n = images.shape[0]
        t0 = time.perf_counter()
        correct = 0
        for i in range(n):
            batch = feed[i : i + 1]
            binding.bind_ortvalue_input(
                self.input_name,
                ort.OrtValue.ortvalue_from_numpy(batch, "cuda", 0),
            )
            binding.bind_output(self.output_name, "cuda", 0)
            self.sess.run_with_iobinding(binding)
            out = binding.get_outputs()[0].numpy()
            if labels is not None and out.argmax() == labels[i]:
                correct += 1
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        result = {
            "fps": n / elapsed,
            "latency_ms": elapsed / n * 1000,
            "total_time": elapsed,
            "vram_mb": max(self._get_gpu_mem_mb() - mem_before, 1),
        }
        if labels is not None:
            result["acc"] = correct / n * 100

        return result

    @staticmethod
    def _get_gpu_mem_mb() -> float:
        try:
            import torch
            free, total = torch.cuda.mem_get_info()
            return (total - free) / 1024**2
        except Exception:
            return 0.0
