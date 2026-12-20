"""CLI entry point for model-run-replay."""

import base64
import json
import os
import sys
from pathlib import Path

import click

from model_run_replay.diff_engine import compute_diff
from model_run_replay.snapshot import RunSnapshot, capture_run, deserialize_snapshot, serialize_snapshot

_STORE_FILE = Path(".model-run-replay.json")


def _load_store() -> dict[str, dict]:
    if _STORE_FILE.exists():
        return json.loads(_STORE_FILE.read_text())
    return {}


def _save_store(store: dict[str, dict]) -> None:
    _STORE_FILE.write_text(json.dumps(store, indent=2))


@click.group()
def main() -> None:
    """Model Run Replay — snapshot and diff training runs."""


@main.command("snapshot")
def snapshot_cmd() -> None:
    """Read a snapshot definition from stdin JSON and create a RunSnapshot.

    Reads JSON from stdin with fields: inputs, config, weights_b64, metrics,
    framework (optional), tags (optional).
    """
    raw = sys.stdin.read()
    data = json.loads(raw)

    weights_bytes = base64.b64decode(data["weights_b64"])
    snap = capture_run(
        inputs=data["inputs"],
        config=data["config"],
        weights_bytes=weights_bytes,
        metrics=data["metrics"],
        framework=data.get("framework", "unknown"),
        tags=data.get("tags", []),
    )

    # Save to local store
    store = _load_store()
    store[snap.run_id] = json.loads(serialize_snapshot(snap))
    _save_store(store)

    click.echo(serialize_snapshot(snap))


@main.command("diff")
@click.argument("run_a_id")
@click.argument("run_b_id")
def diff_cmd(run_a_id: str, run_b_id: str) -> None:
    """Compute a diff between two stored run IDs."""
    store = _load_store()
    if run_a_id not in store:
        raise click.ClickException(f"Run ID not found: {run_a_id}")
    if run_b_id not in store:
        raise click.ClickException(f"Run ID not found: {run_b_id}")

    snap_a = deserialize_snapshot(json.dumps(store[run_a_id]))
    snap_b = deserialize_snapshot(json.dumps(store[run_b_id]))
    diff = compute_diff(snap_a, snap_b)
    click.echo(diff.model_dump_json())


@main.command("serve")
def serve_cmd() -> None:
    """Start the FastAPI server on 0.0.0.0:8000."""
    import uvicorn

    uvicorn.run("model_run_replay.api:app", host="0.0.0.0", port=8000, reload=False)


if __name__ == "__main__":
    main()
