"""Separate TensorFlow process per arm; never import this runtime in the CPU scorer."""
import argparse
import json
import sys
from pathlib import Path


def initialize(threads, exercise=False):
    print("GPU worker: importing TensorFlow", file=sys.stderr, flush=True)
    import tensorflow as tf
    print("GPU worker: configuring TensorFlow", tf.__version__, file=sys.stderr, flush=True)
    tf.config.threading.set_intra_op_parallelism_threads(threads)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    devices = tf.config.list_physical_devices("GPU")
    if len(devices) != 1:
        raise RuntimeError(f"Expected one visible GPU, found {len(devices)}")
    for gpu in devices:
        tf.config.experimental.set_memory_growth(gpu, True)
    identity = dict(tf=tf.__version__, gpu=[
        tf.config.experimental.get_device_details(g).get("device_name", g.name) for g in devices])
    if exercise:
        print("GPU worker: eager matmul", file=sys.stderr, flush=True)
        with tf.device("/GPU:0"):
            matrix = tf.ones((32, 32), dtype=tf.float32)
            value = tf.linalg.matmul(matrix, matrix)
            if "GPU" not in value.device or float(value.numpy()[0, 0]) != 32.:
                raise RuntimeError("GPU smoke matmul failed")
        print("GPU worker: graph/session matmul", file=sys.stderr, flush=True)
        graph=tf.Graph()
        with graph.as_default(),tf.device("/GPU:0"):
            graph_value=tf.matmul(tf.ones((32,32)),tf.ones((32,32)))
        config=tf.compat.v1.ConfigProto(intra_op_parallelism_threads=threads, inter_op_parallelism_threads=1)
        config.gpu_options.allow_growth=True
        with tf.compat.v1.Session(graph=graph,config=config) as session:
            if float(session.run(graph_value)[0,0])!=32.:
                raise RuntimeError("GPU graph/session smoke matmul failed")
    print("GPU worker ready", json.dumps(identity), file=sys.stderr, flush=True)
    return identity


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--probe", action="store_true")
    p.add_argument("--arm")
    p.add_argument("--data", type=Path)
    p.add_argument("--assignment-dir", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.threads < 1:
        p.error("threads must be positive")
    if args.probe:
        if args.arm:
            p.error("probe and arm are mutually exclusive")
        print(json.dumps(initialize(args.threads, exercise=True)), flush=True)
        return
    if not all((args.arm, args.data, args.assignment_dir, args.output)):
        p.error("arm, data, assignment-dir and output are required")
    # Import TF first in a fresh process, without threadpoolctl's live BLAS context.
    identity = initialize(args.threads)
    print("GPU worker: importing experiment", args.arm, flush=True)
    from experiments.historical_fusion_recovery import (
        prepare_data, factor_fit, EncoderConfig, tr, fingerprint, NATIVE, BASELINES,
    )
    declaration = json.loads((args.output / "declaration.json").read_text())
    if args.arm not in (*NATIVE, *("baseline_" + x for x in BASELINES)):
        raise ValueError("Unknown arm")
    if identity != {k: declaration[k] for k in ("tf", "gpu")}:
        raise ValueError("GPU identity mismatch")
    train, val, ctx = prepare_data(args)
    if declaration["split"] != fingerprint(train, val, ctx):
        raise ValueError("Worker split mismatch")
    expected = json.loads((args.output / "expected_workload.json").read_text())
    print("GPU worker: fitting", args.arm, flush=True)
    factor_fit(args.arm, train, ctx, EncoderConfig(**declaration["config"]),
               tr.RefreshConfig(**declaration["refresh"]), args.output, expected)
    print("GPU worker: fit receipt persisted", args.arm, flush=True)


if __name__ == "__main__":
    main()
