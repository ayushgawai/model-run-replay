"""Diff engine — compares two run snapshots and produces fair diffs."""

from typing import Any

from pydantic import BaseModel

from model_run_replay.snapshot import RunSnapshot


class DiffResult(BaseModel):
    """Result of comparing two run snapshots."""

    run_a_id: str
    run_b_id: str
    config_deltas: dict[str, tuple[Any, Any]]
    metric_deltas: dict[str, tuple[float, float]]
    input_schema_match: bool
    weights_changed: bool
    summary: str


def compute_diff(
    snapshot_a: RunSnapshot,
    snapshot_b: RunSnapshot,
) -> DiffResult:
    """Compute a diff between two snapshots.

    Args:
        snapshot_a: The first (baseline) snapshot.
        snapshot_b: The second (candidate) snapshot.

    Returns:
        A DiffResult describing all differences.
    """
    # Config deltas — only changed keys
    config_deltas: dict[str, tuple[Any, Any]] = {}
    all_keys = set(snapshot_a.config.keys()) | set(snapshot_b.config.keys())
    for key in sorted(all_keys):
        val_a = snapshot_a.config.get(key)
        val_b = snapshot_b.config.get(key)
        if val_a != val_b:
            config_deltas[key] = (val_a, val_b)

    # Metric deltas — only changed keys, cast to float
    metric_deltas: dict[str, tuple[float, float]] = {}
    all_metric_keys = set(snapshot_a.metrics.keys()) | set(snapshot_b.metrics.keys())
    for key in sorted(all_metric_keys):
        val_a = snapshot_a.metrics.get(key)
        val_b = snapshot_b.metrics.get(key)
        if val_a != val_b:
            try:
                metric_deltas[key] = (float(val_a), float(val_b))
            except (TypeError, ValueError):
                metric_deltas[key] = (float(val_a or 0), float(val_b or 0))

    input_schema_match = snapshot_a.inputs == snapshot_b.inputs
    weights_changed = snapshot_a.weights_hash != snapshot_b.weights_hash

    parts = []
    n_config = len(config_deltas)
    n_metric = len(metric_deltas)
    if n_config:
        parts.append(f"{n_config} config change{'s' if n_config != 1 else ''}")
    if n_metric:
        parts.append(f"{n_metric} metric change{'s' if n_metric != 1 else ''}")
    if not input_schema_match:
        parts.append("input schema mismatch")
    if weights_changed:
        parts.append("weights changed")
    if not parts:
        summary = "Runs are identical"
    else:
        summary = ", ".join(parts)

    return DiffResult(
        run_a_id=snapshot_a.run_id,
        run_b_id=snapshot_b.run_id,
        config_deltas=config_deltas,
        metric_deltas=metric_deltas,
        input_schema_match=input_schema_match,
        weights_changed=weights_changed,
        summary=summary,
    )


def filter_fair_diff(
    diff: DiffResult,
    preserve_keys: list[str],
) -> DiffResult:
    """Remove specified config keys from the diff result.

    This allows users to ignore irrelevant differences (e.g., random_seed,
    worker_id) when comparing runs for fairness.

    Args:
        diff: The original DiffResult.
        preserve_keys: Config keys to remove from config_deltas.

    Returns:
        A new DiffResult with those keys filtered out.
    """
    filtered_config_deltas = {
        k: v for k, v in diff.config_deltas.items() if k not in preserve_keys
    }
    return diff.model_copy(update={"config_deltas": filtered_config_deltas})
