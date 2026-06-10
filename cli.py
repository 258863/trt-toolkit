"""
trt-toolkit CLI: build engines, run inference, benchmark backends.
"""
import argparse
import logging
import sys


def cmd_build(args):
    """Build TRT engine from ONNX."""
    from trt_toolkit.engine import build_engine
    build_engine(
        onnx_path=args.onnx,
        engine_path=args.output,
        fp16=not args.no_fp16,
        min_batch=args.min_batch,
        opt_batch=args.opt_batch,
        max_batch=args.max_batch,
    )


def cmd_infer(args):
    """Run inference on images using native TRT or ORT."""
    import numpy as np

    images = np.load(args.input)
    if args.backend == "trt":
        from trt_toolkit.inference import TRTInference
        engine = TRTInference(args.model)
    else:
        from trt_toolkit.ort_inference import ORTInference
        engine = ORTInference(args.model)

    out = engine.infer(images) if images.ndim == 4 else engine.infer_single(images)

    if args.output:
        np.save(args.output, out)
        print(f"Saved output: {args.output}")
    else:
        preds = out.argmax(axis=-1)
        print(f"Predictions: {preds}")


def cmd_bench(args):
    """Benchmark ORT/TRT backends."""
    import numpy as np
    from trt_toolkit.benchmark import benchmark_backends, print_benchmark_table

    images = np.load(args.input)
    labels = np.load(args.labels) if args.labels else None
    results = benchmark_backends(
        onnx_path=args.onnx,
        images=images,
        labels=labels,
        engine_path=args.engine,
        warmup=args.warmup,
    )
    print_benchmark_table(results)


def main():
    parser = argparse.ArgumentParser(
        prog="trt-toolkit",
        description="TensorRT engine builder and inference toolkit",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command")

    # build
    p_build = sub.add_parser("build", help="Build TRT engine from ONNX")
    p_build.add_argument("onnx", help="Path to ONNX model")
    p_build.add_argument("-o", "--output", default="model.engine", help="Output engine path")
    p_build.add_argument("--no-fp16", action="store_true", help="Disable FP16")
    p_build.add_argument("--min-batch", type=int, default=1)
    p_build.add_argument("--opt-batch", type=int, default=32)
    p_build.add_argument("--max-batch", type=int, default=64)

    # infer
    p_infer = sub.add_parser("infer", help="Run inference")
    p_infer.add_argument("model", help="Path to .engine or .onnx model")
    p_infer.add_argument("input", help="Path to input .npy file")
    p_infer.add_argument("-o", "--output", help="Save output to .npy")
    p_infer.add_argument("-b", "--backend", choices=["trt", "ort"], default="trt")

    # bench
    p_bench = sub.add_parser("bench", help="Benchmark backends")
    p_bench.add_argument("onnx", help="Path to FP32 ONNX model")
    p_bench.add_argument("input", help="Path to input .npy file")
    p_bench.add_argument("--engine", help="Path to pre-built TRT engine")
    p_bench.add_argument("--labels", help="Path to labels .npy file")
    p_bench.add_argument("--warmup", type=int, default=3)

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    if args.command == "build":
        cmd_build(args)
    elif args.command == "infer":
        cmd_infer(args)
    elif args.command == "bench":
        cmd_bench(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
