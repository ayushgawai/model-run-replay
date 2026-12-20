# model-run-replay

FastAPI service that snapshots model training runs and computes fair diffs for replay comparison.

## Design

```
 CLI (click)
   |
   |  snapshot / diff / serve
   v
 +----------------------------------+
 |          FastAPI App             |
 |  POST /snapshots   - create run  |
 |  GET  /snapshots   - list runs   |
 |  GET  /snapshots/{id} - retrieve |
 |  POST /diff        - compare     |
 |  GET  /health      - liveness    |
 +----+------------------------+----+
      |                        |
      v                        v
 RunSnapshot              DiffResult
 (inputs, config,        (config_deltas,
  weights_hash,           metric_deltas,
  metrics, ...)           schema_match,
                           weights_changed)
```

## Component Table

| Component       | Responsibility                           | Tech                  |
|-----------------|------------------------------------------|-----------------------|
| `snapshot.py`   | Capture & serialize training run state   | Pydantic v2, SHA-256  |
| `diff_engine.py`| Compare two snapshots, filter fair keys  | Pydantic v2           |
| `api.py`        | FastAPI REST endpoints                   | FastAPI, TestClient   |
| `cli.py`        | Click CLI (snapshot, diff, serve)        | Click                 |
| `test_benchmark.py` | Unit tests + pytest-benchmark suite | pytest, pytest-benchmark |
| `synthetic_runs.py` | Synthetic data generator for benches | NumPy, scikit-learn   |

## Install

```bash
pip install -e ".[dev]"
```

## Usage

### Python API

```python
from model_run_replay.snapshot import capture_run, serialize_snapshot, deserialize_snapshot
from model_run_replay.diff_engine import compute_diff, filter_fair_diff
import numpy as np

# Capture a run
weights = np.random.randn(100).tobytes()
snap = capture_run(
    inputs={"x": {"shape": [1000, 20], "dtype": "float32"}},
    config={"lr": 0.01, "epochs": 10, "random_seed": 42},
    weights_bytes=weights,
    metrics={"loss": 0.45, "accuracy": 0.88},
    framework="pytorch",
    tags=["experiment-1"],
)

# Serialize for storage
json_str = serialize_snapshot(snap)

# Round-trip back
restored = deserialize_snapshot(json_str)

# Diff two runs
diff = compute_diff(snap_a, snap_b)
print(diff.summary)
print(diff.config_deltas)
print(diff.metric_deltas)

# Filter out irrelevant keys for fair comparison
fair = filter_fair_diff(diff, preserve_keys=["random_seed", "worker_id"])
```

### CLI

```bash
# Create a snapshot from stdin JSON
cat <<EOF | model-run-replay snapshot
{
  "inputs": {"x": {"shape": [100, 1], "dtype": "float32"}},
  "config": {"lr": 0.01, "epochs": 10},
  "weights_b64": "dGVzdA==",
  "metrics": {"loss": 0.5},
  "framework": "pytorch",
  "tags": ["run-1"]
}
EOF

# Diff two stored runs
model-run-replay diff <run-a-uuid> <run-b-uuid>

# Start the API server
model-run-replay serve
```

### REST API

```bash
# Start server
model-run-replay serve

# Create a snapshot
curl -X POST http://localhost:8000/snapshots \
  -H "Content-Type: application/json" \
  -d '{
    "inputs": {"x": {"shape": [100, 1], "dtype": "float32"}},
    "config": {"lr": 0.01, "epochs": 10},
    "weights_b64": "dGVzdA==",
    "metrics": {"loss": 0.5, "accuracy": 0.9},
    "framework": "pytorch",
    "tags": ["test"]
  }'

# Retrieve a snapshot
curl http://localhost:8000/snapshots/<run_id>

# List all snapshots
curl http://localhost:8000/snapshots

# Diff two runs
curl -X POST http://localhost:8000/diff \
  -H "Content-Type: application/json" \
  -d '{"run_a_id": "...", "run_b_id": "...", "preserve_keys": ["random_seed"]}'

# Health check
curl http://localhost:8000/health
```

## Commands

```bash
# Run tests
pytest tests/test_benchmark.py -v

# Run synthetic data generator (sanity check)
python -m benchmarks.synthetic_runs

# Run with benchmark timing
python -m benchmarks.synthetic_runs --benchmark -n 10

# Run pytest benchmarks
pytest tests/test_benchmark.py --benchmark-json=bench.json
```

## Test Results

Run `pytest tests/test_benchmark.py -v` from the project root. The test suite covers:

- Snapshot capture and field validation
- JSON serialization round-trip
- Config, metric, and weight change detection
- Identical-run comparison (empty deltas)
- Fair-diff key filtering
- REST API create/retrieve/diff/list endpoints (via FastAPI TestClient)
- Snapshot throughput: 100 captures in-process
- Diff throughput: 50 diffs in-process

## Benchmark Results

Run `python -m benchmarks.synthetic_runs` for a sanity table. Expected output shape:

```
   Run      LR  Seed     Loss  Accuracy     F1         Hash
----------------------------------------------------------
     0  0.0010     0   0.5000    0.7000  0.6800  a1b2c3d4e5f6...
     1  0.0015    13   0.4800    0.7300  0.7100  f6e5d4c3b2a1...
```

Run `python -m benchmarks.synthetic_runs --benchmark -n 10` for throughput. Scale down honestly — these are synthetic runs with small arrays (1000 samples, 20 features).

## Limitations

- **In-memory storage only**: The API stores snapshots in a global dict. Restarting the server loses all data. Use the CLI's file-backed store (`.model-run-replay.json`) for persistence, or extend the API with a database.
- **Weights hash only**: Only SHA-256 hashes are stored, not the actual weights. To compare weight values (e.g., parameter norms), store the full tensors separately.
- **Single-process**: The FastAPI server is not designed for concurrent write access across multiple processes.
- **No run lineage**: There is no parent/child relationship tracking between runs. Each run is independent.
- **No authentication**: The API has no auth — suitable for local/dev use only.
- **Synthetic benchmarks are small-scale**: The benchmark suite generates 100 snapshots and diffs them 50 times. Real training runs have larger weights and more complex configs; adjust scale accordingly.
