"""
trt-toolkit: TensorRT engine builder and inference toolkit.

Build TRT engines from ONNX, run inference via native TRT or ORT TRT provider,
and benchmark performance across backends.
"""
__version__ = "0.1.0"

from trt_toolkit.engine import build_engine
from trt_toolkit.inference import TRTInference
from trt_toolkit.ort_inference import ORTInference
