"""Tests for model-run-replay."""

import base64
import json

import pytest
from fastapi.testclient import TestClient

from model_run_replay.diff_engine import compute_diff, filter_fair_diff
from model_run_replay.snapshot import RunSnapshot, capture_run, deserialize_snapshot, serialize_snapshot
from model_run_replay.api import app


# ---------------------------------------------------------------------------
# Snapshot tests
# ---------------------------------------------------------------------------


def test_capture_run_basic():
    snap = capture_run(
        inputs={"x": {"shape": [10, 1], "dtype": "float32"}},
        config={"lr": 0.01, "epochs": 10},
        weights_bytes=b"\x00\x01\x02",
        metrics={"loss": 0.5, "accuracy": 0.92},
        framework="pytorch",
        tags=["production"],
    )
    assert snap.run_id is not None
    assert snap.timestamp is not None
    assert snap.inputs == {"x": {"shape": [10, 1], "dtype": "float32"}}
    assert snap.config == {"lr": 0.01, "epochs": 10}
    assert snap.metrics == {"loss": 0.5, "accuracy": 0.92}
    assert snap.framework == "pytorch"
    assert snap.tags == ["production"]
    assert snap.weights_hash == (
        "59089369f89def01d317a4e4553c0d5f6a350409a4372a3d493367be004dba6d"
    )


def test_serialize_roundtrip():
    snap = capture_run(
        inputs={"a": {"shape": [5], "dtype": "float32"}},
        config={"seed": 42},
        weights_bytes=b"abc",
        metrics={"loss": 1.0},
    )
    json_str = serialize_snapshot(snap)
    restored = deserialize_snapshot(json_str)
    assert restored.run_id == snap.run_id
    assert restored.timestamp == snap.timestamp
    assert restored.inputs == snap.inputs
    assert restored.config == snap.config
    assert restored.weights_hash == snap.weights_hash
    assert restored.metrics == snap.metrics
    assert restored.framework == snap.framework
    assert restored.tags == snap.tags


# ---------------------------------------------------------------------------
# Diff engine tests
# ---------------------------------------------------------------------------


def _make_snap(run_id_suffix, config_overrides, metric_overrides, weights_extra):
    import uuid
    weights = b"base_weights" + weights_extra
    return capture_run(
        inputs={"x": {"shape": [10, 1], "dtype": "float32"}},
        config={"lr": 0.01, "epochs": 10, **config_overrides},
        weights_bytes=weights,
        metrics={"loss": 0.5, "accuracy": 0.9, **metric_overrides},
        framework="pytorch",
        tags=["run_" + run_id_suffix],
    )


def test_diff_detects_config_change():
    snap_a = _make_snap("a", {}, {}, b"")
    snap_b = _make_snap("b", {"lr": 0.02}, {}, b"")
    diff = compute_diff(snap_a, snap_b)
    assert "lr" in diff.config_deltas
    assert diff.config_deltas["lr"] == (0.01, 0.02)


def test_diff_detects_metric_change():
    snap_a = _make_snap("a", {}, {}, b"")
    snap_b = _make_snap("b", {}, {"loss": 0.3}, b"")
    diff = compute_diff(snap_a, snap_b)
    assert "loss" in diff.metric_deltas
    assert diff.metric_deltas["loss"] == (0.5, 0.3)


def test_diff_detects_weights_change():
    snap_a = _make_snap("a", {}, {}, b"")
    snap_b = _make_snap("b", {}, {}, b"_changed")
    diff = compute_diff(snap_a, snap_b)
    assert diff.weights_changed is True


def test_diff_identical_runs():
    snap = _make_snap("same", {}, {}, b"")
    diff = compute_diff(snap, snap)
    assert diff.config_deltas == {}
    assert diff.metric_deltas == {}
    assert diff.weights_changed is False
    assert diff.input_schema_match is True
    assert diff.summary == "Runs are identical"


def test_filter_fair_diff():
    snap_a = _make_snap("a", {}, {}, b"")
    snap_b = _make_snap("b", {"random_seed": 99, "lr": 0.02, "worker_id": 3}, {}, b"")
    diff = compute_diff(snap_a, snap_b)
    assert "random_seed" in diff.config_deltas
    assert "worker_id" in diff.config_deltas
    assert "lr" in diff.config_deltas

    filtered = filter_fair_diff(diff, ["random_seed", "worker_id"])
    assert "random_seed" not in filtered.config_deltas
    assert "worker_id" not in filtered.config_deltas
    assert "lr" in filtered.config_deltas


# ---------------------------------------------------------------------------
# API tests
# ---------------------------------------------------------------------------


client = TestClient(app)


def _make_b64_weights(extra: bytes = b"") -> str:
    return base64.b64encode(b"weights_data" + extra).decode()


def test_api_create_and_retrieve():
    payload = {
        "inputs": {"x": {"shape": [10, 1], "dtype": "float32"}},
        "config": {"lr": 0.01},
        "weights_b64": _make_b64_weights(),
        "metrics": {"loss": 0.5, "accuracy": 0.9},
        "framework": "pytorch",
        "tags": ["test"],
    }
    resp = client.post("/snapshots", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    run_id = data["run_id"]

    resp2 = client.get(f"/snapshots/{run_id}")
    assert resp2.status_code == 200
    back = resp2.json()
    assert back["run_id"] == run_id
    assert back["config"]["lr"] == 0.01
    assert back["metrics"]["loss"] == 0.5
    assert back["framework"] == "pytorch"


def test_api_diff_endpoint():
    payload_a = {
        "inputs": {"x": {"shape": [10, 1], "dtype": "float32"}},
        "config": {"lr": 0.01, "epochs": 10},
        "weights_b64": _make_b64_weights(),
        "metrics": {"loss": 0.5, "accuracy": 0.9},
    }
    payload_b = {
        "inputs": {"x": {"shape": [10, 1], "dtype": "float32"}},
        "config": {"lr": 0.02, "epochs": 10},
        "weights_b64": _make_b64_weights(b"_diff"),
        "metrics": {"loss": 0.3, "accuracy": 0.95},
    }
    r_a = client.post("/snapshots", json=payload_a).json()
    r_b = client.post("/snapshots", json=payload_b).json()

    resp = client.post(
        "/diff",
        json={
            "run_a_id": r_a["run_id"],
            "run_b_id": r_b["run_id"],
            "preserve_keys": [],
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["weights_changed"] is True
    assert "lr" in data["config_deltas"]
    assert "loss" in data["metric_deltas"]


def test_api_list_snapshots():
    # Ensure we start fresh for this test by checking the list is at least populated
    resp = client.get("/snapshots")
    assert resp.status_code == 200
    assert "run_ids" in resp.json()


# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------


def benchmark_snapshot_throughput(benchmark):
    """Benchmark: create 100 snapshots."""
    import numpy as np

    def create_100():
        for i in range(100):
            capture_run(
                inputs={"x": {"shape": [10, 1], "dtype": "float32"}},
                config={"lr": 0.01, "seed": i},
                weights_bytes=np.random.randn(100).tobytes(),
                metrics={"loss": 0.5, "accuracy": 0.9},
            )

    benchmark(create_100)


def benchmark_diff_computation(benchmark):
    """Benchmark: compute diff 50 times."""
    import numpy as np

    snap_a = capture_run(
        inputs={"x": {"shape": [10, 1], "dtype": "float32"}},
        config={"lr": 0.01, "epochs": 10},
        weights_bytes=np.random.randn(100).tobytes(),
        metrics={"loss": 0.5, "accuracy": 0.9},
    )
    snap_b = capture_run(
        inputs={"x": {"shape": [10, 1], "dtype": "float32"}},
        config={"lr": 0.02, "epochs": 10},
        weights_bytes=np.random.randn(100).tobytes(),
        metrics={"loss": 0.3, "accuracy": 0.95},
    )

    def diff_50():
        for _ in range(50):
            compute_diff(snap_a, snap_b)

    benchmark(diff_50)
