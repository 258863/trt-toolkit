# trt-toolkit

TensorRT engine builder and inference toolkit. Build TRT engines from ONNX models, run inference via native TensorRT or ONNX Runtime TRT provider, and benchmark performance across backends.

## Features

- **Engine Builder** - Compile ONNX models to serialized TensorRT `.engine` files with FP16 support
- **Native TRT Inference** - Low-latency async inference using `execute_async_v3` with IOBinding
- **ORT TRT Inference** - ONNX Runtime with TensorrtExecutionProvider for easy deployment
- **Benchmark** - Compare ORT CUDA, ORT TRT, and native TRT performance side by side

## Install

```bash
pip install tensorrt onnxruntime numpy torch
```

## Quick Start

### Build TRT Engine

```bash
python -m trt_toolkit build model.onnx -o model.engine
```

Options:
- `--no-fp16` - build FP32 engine
- `--min-batch 1 --opt-batch 32 --max-batch 64` - set batch profile

### Inference

```bash
# Native TRT
python -m trt_toolkit infer model.engine input.npy -o output.npy

# ORT TRT
python -m trt_toolkit infer model.onnx input.npy -b ort
```

### Benchmark All Backends

```bash
python -m trt_toolkit bench model.onnx input.npy --engine model.engine
```

## Python API

### Build Engine

```python
from trt_toolkit.engine import build_engine

build_engine("model.onnx", "model.engine", fp16=True)
```

### Native TRT Inference

```python
from trt_toolkit.inference import TRTInference
import numpy as np

trt = TRTInference("model.engine")
output = trt.infer(np.load("images.npy"))
```

### ORT TRT Inference

```python
from trt_toolkit.ort_inference import ORTInference

ort = ORTInference("model.onnx", trt_fp16=True)
output = ort.infer(np.load("images.npy"))
```

### Benchmark

```python
from trt_toolkit.benchmark import benchmark_backends, print_benchmark_table

results = benchmark_backends("model.onnx", images, engine_path="model.engine")
print_benchmark_table(results)
```

## TRT DLL Loading (Windows)

On Windows, TensorRT DLLs are auto-loaded from `{python_dir}/Lib/site-packages/tensorrt_libs`. This happens automatically - no manual PATH configuration needed.

## Requirements

- Python 3.9+
- NVIDIA GPU (compute capability 7.0+ for FP16)
- TensorRT 8.6+
- ONNX Runtime GPU
- PyTorch (for CUDA stream management)

## License

MIT
