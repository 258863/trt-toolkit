"""
TensorRT engine builder: ONNX -> serialized .engine file.
"""
import os
import time
import logging

logger = logging.getLogger(__name__)

try:
    import tensorrt as trt
except ImportError:
    trt = None


def auto_load_trt_libs():
    """Auto-load TRT DLLs from tensorrt_libs next to the Python executable."""
    if trt is None:
        raise ImportError(
            "tensorrt is not installed. Install via: pip install tensorrt"
        )
    import sys
    py_dir = os.path.dirname(sys.executable)
    trt_libs = os.path.join(py_dir, "Lib", "site-packages", "tensorrt_libs")
    if os.path.isdir(trt_libs):
        os.add_dll_directory(trt_libs)
        logger.debug("Added TRT DLL directory: %s", trt_libs)


def build_engine(
    onnx_path: str,
    engine_path: str,
    fp16: bool = True,
    min_batch: int = 1,
    opt_batch: int = 32,
    max_batch: int = 64,
    workspace_size_mb: int = 256,
):
    """
    Build a TensorRT engine from an ONNX model.

    Args:
        onnx_path: Path to the input ONNX model.
        engine_path: Path to write the serialized .engine file.
        fp16: Enable FP16 inference.
        min_batch: Minimum batch size for optimization profile.
        opt_batch: Optimal batch size for optimization profile.
        max_batch: Maximum batch size for optimization profile.
        workspace_size_mb: GPU workspace in MB for TRT builder.

    Returns:
        True if the engine was built successfully.
    """
    auto_load_trt_libs()

    trt_logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(trt_logger)
    flag = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(flag)
    parser = trt.OnnxParser(network, trt_logger)

    logger.info("Loading ONNX: %s", onnx_path)
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                logger.error("Parse error: %s", parser.get_error(i))
            return False

    input_tensor = network.get_input(0)
    logger.info("Input: %s, shape=%s", input_tensor.name, input_tensor.shape)

    profile = builder.create_optimization_profile()
    shape = input_tensor.shape  # (-1, C, H, W)
    c, h, w = shape[1], shape[2], shape[3]
    profile.set_shape(
        input_tensor.name,
        (min_batch, c, h, w),
        (opt_batch, c, h, w),
        (max_batch, c, h, w),
    )

    config = builder.create_builder_config()
    config.add_optimization_profile(profile)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_size_mb << 20)

    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)
        logger.info("FP16 enabled")

    logger.info("Building engine...")
    t0 = time.perf_counter()
    serialized = builder.build_serialized_network(network, config)
    elapsed = time.perf_counter() - t0

    if serialized is None:
        logger.error("Engine build failed")
        return False

    logger.info("Built in %.1fs", elapsed)

    with open(engine_path, "wb") as f:
        f.write(serialized)
    sz = os.path.getsize(engine_path) / 1024 / 1024
    logger.info("Saved: %s (%.2f MB)", engine_path, sz)
    return True
