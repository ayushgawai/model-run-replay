"""Generate synthetic training runs for benchmarking."""

import argparse
import hashlib
import time

import numpy as np
from sklearn.datasets import make_classification


def generate_synthetic_run(
    run_index: int,
    n_samples: int = 1000,
    n_features: int = 20,
    n_classes: int = 2,
) -> dict:
    """Generate one synthetic training run.

    Args:
        run_index: Index of the run (used to vary config slightly).
        n_samples: Number of samples in the dataset.
        n_features: Number of features.
        n_classes: Number of target classes.

    Returns:
        Dict with config, weights_hash, metrics, and timing info.
    """
    rng = np.random.default_rng(run_index * 7 + 3)

    # Vary config slightly per run
    config = {
        "run_index": run_index,
        "learning_rate": round(0.001 + run_index * 0.0005, 4),
        "batch_size": 32,
        "epochs": 10,
        "random_seed": run_index * 13,
    }

    # Generate dataset
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=min(15, n_features),
        n_redundant=2,
        n_classes=n_classes,
        random_state=run_index * 7 + 3,
    )

    # Simulate model weights
    weights = rng.standard_normal(n_features)
    weights_bytes = weights.tobytes()
    weights_hash = hashlib.sha256(weights_bytes).hexdigest()[:16]

    # Simulate metrics (vary slightly per run)
    base_loss = 0.5 - run_index * 0.02
    base_acc = 0.7 + run_index * 0.03
    noise = rng.uniform(-0.02, 0.02)
    metrics = {
        "loss": round(max(0.01, base_loss + noise), 4),
        "accuracy": round(min(1.0, max(0.0, base_acc + noise)), 4),
        "f1_score": round(max(0.0, base_acc + noise - 0.02), 4),
    }

    return {
        "run_index": run_index,
        "config": config,
        "weights_hash": weights_hash,
        "metrics": metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic training runs")
    parser.add_argument(
        "-n", "--num-runs", type=int, default=5, help="Number of synthetic runs"
    )
    parser.add_argument(
        "--benchmark", action="store_true", help="Time the throughput"
    )
    args = parser.parse_args()

    if args.benchmark:
        start = time.perf_counter()

    results = []
    for i in range(args.num_runs):
        results.append(generate_synthetic_run(i))

    if args.benchmark:
        elapsed = time.perf_counter() - start
        print(f"Generated {args.num_runs} runs in {elapsed:.4f}s")
        print(f"Throughput: {args.num_runs / elapsed:.1f} runs/s\n")

    # Print summary table
    header = f"{'Run':>4}  {'LR':>8}  {'Seed':>5}  {'Loss':>7}  {'Accuracy':>9}  {'F1':>6}  {'Hash':>10}"
    print(header)
    print("-" * len(header))
    for r in results:
        c = r["config"]
        m = r["metrics"]
        print(
            f"{r['run_index']:>4}  {c['learning_rate']:>8.4f}  {c['random_seed']:>5}  "
            f"{m['loss']:>7.4f}  {m['accuracy']:>9.4f}  {m['f1_score']:>6.4f}  "
            f"{r['weights_hash']:>10}"
        )


if __name__ == "__main__":
    main()
