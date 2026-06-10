"""
Native TensorRT inference: load .engine and run async inference.
"""
import os
import logging
from typing import Optional, List, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)

try:
    import tensorrt as trt
except ImportError:
    trt = None


def _ensure_trt():
    if trt is None:
        raise ImportError("tensorrt is not installed")
    import sys
    py_dir = os.path.dirname(sys.executable)
    trt_libs = os.path.join(py_dir, "Lib", "site-packages", "tensorrt_libs")
    if os.path.isdir(trt_libs):
        os.add_dll_directory(trt_libs)


class TRTInference:
    """Native TensorRT inference wrapper with async execution."""

    def __init__(self, engine_path: str):
        _ensure_trt()
        self.engine_path = engine_path
        logger.info("Loading engine: %s", engine_path)
        trt_logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(trt_logger)
        with open(engine_path, "rb") as f:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()

        self.input_name = None
        self.output_name = None
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.input_name = name
            else:
                self.output_name = name

        self.stream = torch.cuda.Stream()
        logger.info("Engine loaded. Input: %s, Output: %s", self.input_name, self.output_name)

    def infer(self, images: np.ndarray, dtype=np.float32) -> np.ndarray:
        """
        Run inference on a batch of images.

        Args:
            images: numpy array of shape (N, C, H, W).
            dtype: input tensor dtype (float32 or float16).

        Returns:
            numpy array of model output logits.
        """
        batch = images.shape[0]
        self.context.set_input_shape(self.input_name, images.shape)
        output_shape = tuple(self.context.get_tensor_shape(self.output_name))

        d_input = torch.from_numpy(images).to(device="cuda", dtype=dtype)
        d_output = torch.empty(output_shape, dtype=dtype, device="cuda")

        self.context.set_tensor_address(self.input_name, d_input.data_ptr())
        self.context.set_tensor_address(self.output_name, d_output.data_ptr())

        with torch.cuda.stream(self.stream):
            self.context.execute_async_v3(self.stream.cuda_stream)
        torch.cuda.synchronize()

        return d_output.cpu().numpy()

    def infer_single(self, image: np.ndarray, dtype=np.float32) -> np.ndarray:
        """Run inference on a single image (1, C, H, W)."""
        if image.ndim == 3:
            image = image[np.newaxis, ...]
        return self.infer(image, dtype)

    def benchmark(
        self,
        images: np.ndarray,
        labels: Optional[np.ndarray] = None,
        warmup: int = 10,
    ) -> dict:
        """
        Benchmark inference throughput and accuracy.

        Args:
            images: numpy array (N, C, H, W).
            labels: optional ground truth labels for accuracy check.
            warmup: number of warmup iterations.

        Returns:
            Dict with fps, latency_ms, acc, total time.
        """
        n = images.shape[0]
        self.context.set_input_shape(self.input_name, (1, *images.shape[1:]))
        output_shape = tuple(self.context.get_tensor_shape(self.output_name))

        gpu_all = torch.from_numpy(images).to(device="cuda", dtype=torch.float32)
        d_input = torch.empty(1, *images.shape[1:], dtype=torch.float32, device="cuda")
        d_output = torch.empty(output_shape, dtype=torch.float32, device="cuda")
        self.context.set_tensor_address(self.input_name, d_input.data_ptr())
        self.context.set_tensor_address(self.output_name, d_output.data_ptr())

        for i in range(min(warmup, n)):
            d_input.copy_(gpu_all[i : i + 1])
            with torch.cuda.stream(self.stream):
                self.context.execute_async_v3(self.stream.cuda_stream)
        torch.cuda.synchronize()

        import time
        t0 = time.perf_counter()
        for i in range(n):
            d_input.copy_(gpu_all[i : i + 1])
            with torch.cuda.stream(self.stream):
                self.context.execute_async_v3(self.stream.cuda_stream)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        result = {
            "fps": n / elapsed,
            "latency_ms": elapsed / n * 1000,
            "total_time": elapsed,
        }

        if labels is not None:
            correct = 0
            check_n = min(100, n)
            for i in range(check_n):
                d_input.copy_(gpu_all[i : i + 1])
                with torch.cuda.stream(self.stream):
                    self.context.execute_async_v3(self.stream.cuda_stream)
                torch.cuda.synchronize()
                if d_output.cpu().numpy().argmax() == labels[i]:
                    correct += 1
            result["acc"] = correct / check_n * 100

        del gpu_all, d_input, d_output
        torch.cuda.empty_cache()
        return result
