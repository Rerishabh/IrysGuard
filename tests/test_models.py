"""Tests for IrysGuard typed data models and validation."""

from __future__ import annotations

import pytest

from irysguard.journal import compute_payload_hash, compute_record_hash
from irysguard.models import (
    GENESIS_HASH,
    JournalCorruptionError,
    JournalRecord,
    OperationResult,
    StateSnapshot,
    VersionConflictError,
)


def _make_record(**overrides: object) -> JournalRecord:
    payload = dict(overrides.pop("payload", {"k": "v"}))  # type: ignore[arg-type]
    rec = JournalRecord(
        operation_id=str(overrides.pop("operation_id", "op-1")),
        expected_version=int(overrides.pop("expected_version", 0)),  # type: ignore[arg-type]
        resulting_version=int(overrides.pop("resulting_version", 1)),  # type: ignore[arg-type]
        operation_type=str(overrides.pop("operation_type", "add_entry")),
        payload_hash=str(overrides.pop("payload_hash", compute_payload_hash(payload))),
        previous_record_hash=str(overrides.pop("previous_record_hash", GENESIS_HASH)),
        current_record_hash=str(overrides.pop("current_record_hash", GENESIS_HASH)),
        phase=overrides.pop("phase", "committed"),  # type: ignore[arg-type]
        sequence=int(overrides.pop("sequence", 0)),  # type: ignore[arg-type]
        payload=payload,
    )
    if "current_record_hash" not in overrides:
        rec.current_record_hash = compute_record_hash(rec)
    return rec


def test_journal_record_roundtrip() -> None:
    rec = _make_record(payload={"b": 2, "a": 1})
    restored = JournalRecord.from_dict(rec.to_dict())
    assert restored == rec


def test_journal_record_validation() -> None:
    with pytest.raises(ValueError, match="operation_id"):
        _make_record(operation_id="  ")

    with pytest.raises(ValueError, match="phase"):
        _make_record(phase="unknown")

    with pytest.raises(ValueError, match="resulting_version must be > expected_version"):
        _make_record(expected_version=3, resulting_version=2)

    with pytest.raises(ValueError, match="resulting_version must be > expected_version"):
        _make_record(expected_version=3, resulting_version=3, phase="committed")

    aborted = _make_record(expected_version=3, resulting_version=3, phase="aborted")
    assert aborted.phase == "aborted"

    with pytest.raises(JournalCorruptionError, match="Missing required"):
        JournalRecord.from_dict({"operation_id": "op-1"})


def test_state_snapshot_roundtrip() -> None:
    snap = StateSnapshot(
        version=2,
        state={"entries": [{"id": "e1"}]},
        last_operation_id="op-2",
        committed_operation_ids=["op-1", "op-2"],
    )
    restored = StateSnapshot.from_dict(snap.to_dict())
    assert restored.version == 2
    assert restored.state == {"entries": [{"id": "e1"}]}
    assert restored.committed_operation_ids == ["op-1", "op-2"]


def test_operation_result_and_version_conflict_error() -> None:
    res = OperationResult(
        operation_id="op-1",
        status="committed",
        version=1,
        record_hash="a" * 64,
        result={"created": 1},
    )
    assert res.status == "committed"
    assert not res.replayed

    err = VersionConflictError(expected_version=1, actual_version=3, operation_id="op-9")
    assert err.expected_version == 1
    assert err.actual_version == 3
    assert "op-9" in str(err)
