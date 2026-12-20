"""FastAPI application for model run replay."""

import base64
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel

from model_run_replay.diff_engine import compute_diff, filter_fair_diff
from model_run_replay.snapshot import RunSnapshot, capture_run

app = FastAPI(title="model-run-replay")

# In-memory storage: run_id -> RunSnapshot
_store: dict[str, RunSnapshot] = {}


class SnapshotRequest(BaseModel):
    inputs: dict[str, Any]
    config: dict[str, Any]
    weights_b64: str
    metrics: dict[str, Any]
    framework: str = "unknown"
    tags: list[str] = []


class DiffRequest(BaseModel):
    run_a_id: str
    run_b_id: str
    preserve_keys: list[str] = []


class SnapshotResponse(BaseModel):
    run_id: str
    timestamp: str
    inputs: dict
    config: dict
    weights_hash: str
    metrics: dict
    framework: str
    tags: list[str]


@app.get("/health")
def health() -> dict[str, str]:
    """Health check endpoint."""
    return {"status": "ok"}


@app.get("/snapshots")
def list_snapshots() -> dict[str, list[str]]:
    """List all stored run IDs."""
    return {"run_ids": sorted(_store.keys())}


@app.post("/snapshots", response_model=SnapshotResponse)
def create_snapshot(req: SnapshotRequest) -> SnapshotResponse:
    """Create a new run snapshot."""
    weights_bytes = base64.b64decode(req.weights_b64)
    snapshot = capture_run(
        inputs=req.inputs,
        config=req.config,
        weights_bytes=weights_bytes,
        metrics=req.metrics,
        framework=req.framework,
        tags=req.tags,
    )
    _store[snapshot.run_id] = snapshot
    return SnapshotResponse(
        run_id=snapshot.run_id,
        timestamp=snapshot.timestamp.isoformat(),
        inputs=snapshot.inputs,
        config=snapshot.config,
        weights_hash=snapshot.weights_hash,
        metrics=snapshot.metrics,
        framework=snapshot.framework,
        tags=snapshot.tags,
    )


@app.get("/snapshots/{run_id}", response_model=SnapshotResponse)
def get_snapshot(run_id: str) -> SnapshotResponse:
    """Retrieve a stored snapshot by run ID."""
    snapshot = _store[run_id]
    return SnapshotResponse(
        run_id=snapshot.run_id,
        timestamp=snapshot.timestamp.isoformat(),
        inputs=snapshot.inputs,
        config=snapshot.config,
        weights_hash=snapshot.weights_hash,
        metrics=snapshot.metrics,
        framework=snapshot.framework,
        tags=snapshot.tags,
    )


@app.post("/diff")
def diff_runs(req: DiffRequest) -> dict[str, Any]:
    """Compute a diff between two stored snapshots."""
    snap_a = _store[req.run_a_id]
    snap_b = _store[req.run_b_id]
    diff = compute_diff(snap_a, snap_b)
    if req.preserve_keys:
        diff = filter_fair_diff(diff, req.preserve_keys)
    return diff.model_dump()
