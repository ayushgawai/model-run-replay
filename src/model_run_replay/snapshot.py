"""Run snapshot model — captures a single training run's state."""

import hashlib
import json
import uuid
from datetime import datetime, timezone

from pydantic import BaseModel


class RunSnapshot(BaseModel):
    """Immutable snapshot of a model training run."""

    run_id: str
    timestamp: datetime
    inputs: dict
    config: dict
    weights_hash: str
    metrics: dict
    framework: str = "unknown"
    tags: list[str] = []


def capture_run(
    inputs: dict,
    config: dict,
    weights_bytes: bytes,
    metrics: dict,
    framework: str = "unknown",
    tags: list[str] | None = None,
) -> RunSnapshot:
    """Capture a new run snapshot.

    Args:
        inputs: Feature schema (names, shapes, dtypes).
        config: Hyperparameters, random seeds, env info.
        weights_bytes: Raw model weight bytes.
        metrics: Loss, accuracy, etc.
        framework: ML framework name.
        tags: Optional list of tags.

    Returns:
        A populated RunSnapshot.
    """
    weights_hash = hashlib.sha256(weights_bytes).hexdigest()
    return RunSnapshot(
        run_id=str(uuid.uuid4()),
        timestamp=datetime.now(timezone.utc),
        inputs=inputs,
        config=config,
        weights_hash=weights_hash,
        metrics=metrics,
        framework=framework,
        tags=tags or [],
    )


def serialize_snapshot(snapshot: RunSnapshot) -> str:
    """Serialize a RunSnapshot to a JSON string.

    Args:
        snapshot: The snapshot to serialize.

    Returns:
        JSON string representation.
    """
    return snapshot.model_dump_json()


def deserialize_snapshot(json_str: str) -> RunSnapshot:
    """Deserialize a JSON string back into a RunSnapshot.

    Args:
        json_str: JSON string produced by serialize_snapshot.

    Returns:
        Reconstructed RunSnapshot.
    """
    data = json.loads(json_str)
    return RunSnapshot.model_validate(data)
