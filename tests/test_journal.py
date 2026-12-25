"""Tests for IrysGuard WAL-first journal, locking, snapshots, and recovery."""

from __future__ import annotations

import json
import multiprocessing
from pathlib import Path
from unittest.mock import patch

import pytest

from irysguard.journal import (
    FileLock,
    Journal,
    canonical_json,
    compute_payload_hash,
    compute_record_hash,
    load_snapshot,
    save_snapshot,
)
from irysguard.models import (
    GENESIS_HASH,
    DuplicateOperationError,
    IncompleteRecordError,
    JournalCorruptionError,
    JournalRecord,
    StateSnapshot,
    VersionConflictError,
)


def _counter_reducer(state: dict, payload: dict) -> tuple[dict, dict]:
    """Pure deterministic reducer for counter operations."""
    next_val = int(state.get("count", 0)) + int(payload.get("delta", 0))
    return {"count": next_val}, {"count": next_val}


def _items_reducer(state: dict, payload: dict) -> tuple[dict, dict]:
    items = list(state.get("items", []))
    items.extend(payload.get("items", []))
    return {"items": items}, {"added": len(payload.get("items", []))}


def _worker_increment_with_lock(
    journal_path_str: str,
    op_id: str,
    expected_version: int,
) -> str:
    """Top-level multiprocessing worker for Windows spawn compatibility."""
    journal = Journal(journal_path_str, lock_timeout=5.0)
    try:
        res = journal.execute_transaction(
            operation_id=op_id,
            expected_version=expected_version,
            operation_type="inc",
            payload={"delta": 1},
            reducer=_counter_reducer,
        )
        return res.status
    except VersionConflictError:
        return "conflict"


def _worker_occ_retry_loop(
    journal_path_str: str,
    snapshot_path_str: str,
    worker_id: int,
    increments: int,
) -> int:
    """4-process OCC contention worker: reads version, retries on VersionConflictError."""
    journal = Journal(journal_path_str, lock_timeout=10.0)
    snap_path = Path(snapshot_path_str)
    succeeded = 0
    for i in range(increments):
        op_id = f"w{worker_id}-op-{i}"
        while True:
            expected_v = journal.verify_integrity().current_version
            try:
                res = journal.execute_transaction(
                    operation_id=op_id,
                    expected_version=expected_v,
                    operation_type="inc",
                    payload={"delta": 1},
                    reducer=_counter_reducer,
                    snapshot_path=snap_path,
                )
                if res.status == "committed":
                    succeeded += 1
                break
            except VersionConflictError:
                continue
    return succeeded


def test_deterministic_journal_serialization(tmp_path: Path) -> None:
    j_path = tmp_path / "journal.jsonl"
    journal = Journal(j_path)

    journal.execute_transaction(
        operation_id="op-1",
        expected_version=0,
        operation_type="add_entry",
        payload={"z": 2, "a": 1},
    )

    raw_lines = j_path.read_text(encoding="utf-8").splitlines()
    assert len(raw_lines) == 2
    prep_obj = json.loads(raw_lines[0])
    commit_obj = json.loads(raw_lines[1])

    assert prep_obj["phase"] == "prepared"
    assert commit_obj["phase"] == "committed"
    assert raw_lines[0] == canonical_json(prep_obj)
    assert raw_lines[1] == canonical_json(commit_obj)


def test_hash_chain_verification(tmp_path: Path) -> None:
    journal = Journal(tmp_path / "journal.jsonl")
    r1 = journal.execute_transaction("op-1", 0, "add", {"delta": 1}, _counter_reducer)
    r2 = journal.execute_transaction("op-2", 1, "add", {"delta": 2}, _counter_reducer)

    records = journal.read_records()
    assert len(records) == 4
    assert records[0].previous_record_hash == GENESIS_HASH
    for i in range(1, len(records)):
        assert records[i].previous_record_hash == records[i - 1].current_record_hash

    inspection = journal.verify_integrity()
    assert inspection.record_count == 4
    assert inspection.current_version == 2
    assert inspection.head_hash == r2.record_hash
    assert inspection.committed_operation_ids == ("op-1", "op-2")
    assert inspection.prepared_uncommitted == ()
    assert r1.version == 1


def test_tampered_record_detection(tmp_path: Path) -> None:
    j_path = tmp_path / "journal.jsonl"
    journal = Journal(j_path)
    journal.execute_transaction("op-1", 0, "add", {"amount": 100})
    journal.execute_transaction("op-2", 1, "add", {"amount": 200})

    lines = j_path.read_text(encoding="utf-8").splitlines()
    tampered = json.loads(lines[1])
    tampered["payload"]["amount"] = 999
    lines[1] = canonical_json(tampered)
    j_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with pytest.raises(JournalCorruptionError, match="Payload hash mismatch"):
        journal.read_records()


def test_tampered_chain_link_detection(tmp_path: Path) -> None:
    j_path = tmp_path / "journal.jsonl"
    journal = Journal(j_path)
    journal.execute_transaction("op-1", 0, "add", {"x": 1})
    journal.execute_transaction("op-2", 1, "add", {"x": 2})

    lines = j_path.read_text(encoding="utf-8").splitlines()
    broken = json.loads(lines[2])
    broken["previous_record_hash"] = "f" * 64
    lines[2] = canonical_json(broken)
    j_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with pytest.raises(JournalCorruptionError, match="Broken hash chain"):
        journal.read_records()


def test_duplicate_operation_ids_never_replay_and_preserve_result(tmp_path: Path) -> None:
    journal = Journal(tmp_path / "journal.jsonl")
    calls = 0

    def tracked_reducer(state: dict, payload: dict) -> tuple[dict, dict]:
        nonlocal calls
        calls += 1
        return _counter_reducer(state, payload)

    first = journal.execute_transaction("op-dup", 0, "inc", {"delta": 42}, tracked_reducer)
    second = journal.execute_transaction("op-dup", 0, "inc", {"delta": 42}, tracked_reducer)

    assert first.status == "committed"
    assert first.result == {"count": 42}
    assert second.status == "duplicate"
    assert second.version == first.version
    assert second.record_hash == first.record_hash
    assert second.result == {"count": 42}
    assert calls == 1

    # Prepared-but-uncommitted duplicate is rejected explicitly
    journal.prepare_operation("op-pending", 1, "inc", {"delta": 1})
    with pytest.raises(DuplicateOperationError):
        journal.prepare_operation("op-pending", 1, "inc", {"delta": 1})


def test_version_conflict_rejected(tmp_path: Path) -> None:
    journal = Journal(tmp_path / "journal.jsonl")
    journal.execute_transaction("op-1", 0, "init", {"delta": 1}, _counter_reducer)

    with pytest.raises(VersionConflictError) as exc_info:
        journal.execute_transaction("op-2", 0, "stale", {"delta": 2}, _counter_reducer)
    assert exc_info.value.expected_version == 0
    assert exc_info.value.actual_version == 1


def test_lock_acquisition_release_and_contention(tmp_path: Path) -> None:
    lock_path = tmp_path / "state.lock"
    lock1 = FileLock(lock_path, timeout=0.2, poll_interval=0.01)
    lock2 = FileLock(lock_path, timeout=0.15, poll_interval=0.01)

    with lock1:
        assert lock1.is_locked
        with pytest.raises(TimeoutError):
            lock2.acquire()

    assert not lock1.is_locked
    with lock2:
        assert lock2.is_locked
    assert not lock2.is_locked


def test_cross_process_lock_prevents_lost_updates(tmp_path: Path) -> None:
    j_path = tmp_path / "journal.jsonl"
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(processes=2) as pool:
        results = pool.starmap(
            _worker_increment_with_lock,
            [(str(j_path), "op-a", 0), (str(j_path), "op-b", 0)],
        )

    assert sorted(results) == ["committed", "conflict"]
    inspection = Journal(j_path).verify_integrity()
    assert inspection.current_version == 1
    assert len(inspection.committed_operation_ids) == 1


def test_atomic_snapshot_replacement_and_failure_safety(tmp_path: Path) -> None:
    snap_path = tmp_path / "state.json"
    s1 = StateSnapshot(version=1, state={"count": 1}, committed_operation_ids=["op-1"])
    save_snapshot(s1, snap_path)

    loaded1 = load_snapshot(snap_path)
    assert loaded1.version == 1
    assert loaded1.state == {"count": 1}

    s2 = StateSnapshot(version=2, state={"count": 2}, committed_operation_ids=["op-1", "op-2"])
    with patch("irysguard.journal.os.replace", side_effect=OSError("disk full")):
        with pytest.raises(OSError, match="disk full"):
            save_snapshot(s2, snap_path)

    loaded_after_fail = load_snapshot(snap_path)
    assert loaded_after_fail.version == 1
    assert loaded_after_fail.state == {"count": 1}
    assert list(tmp_path.glob("*.tmp")) == []

    save_snapshot(s2, snap_path)
    assert load_snapshot(snap_path).version == 2


def test_interrupted_journal_write_and_recovery(tmp_path: Path) -> None:
    j_path = tmp_path / "journal.jsonl"
    journal = Journal(j_path)
    journal.execute_transaction("op-1", 0, "add", {"items": ["a"]}, _items_reducer)
    journal.prepare_operation("op-2", 1, "add", {"items": ["b"]})

    with open(j_path, "ab") as f:
        f.write(b'{"sequence":3,"operation_id":"op-3"')

    with pytest.raises(IncompleteRecordError) as exc_info:
        journal.read_records()
    assert exc_info.value.valid_bytes > 0

    removed = journal.truncate_incomplete_tail()
    assert removed > 0

    recovered, uncommitted = journal.recover_state(_items_reducer)
    assert recovered.version == 1
    assert recovered.state == {"items": ["a"]}
    assert recovered.committed_operation_ids == ["op-1"]
    assert len(uncommitted) == 1
    assert uncommitted[0].operation_id == "op-2"

    recovered_again, _ = journal.recover_state(_items_reducer, snapshot=recovered)
    assert recovered_again.state == {"items": ["a"]}
    assert recovered_again.version == 1


# --- Proof Tests for WAL-First Protocol ---


def test_crash_between_committed_and_save_snapshot_recovers_cleanly(tmp_path: Path) -> None:
    """Proof 1: Crash after COMMITTED fsynced but before save_snapshot() heals via replay."""
    j_path = tmp_path / "journal.jsonl"
    snap_path = tmp_path / "state.json"
    journal = Journal(j_path)

    journal.execute_transaction(
        "op-1", 0, "inc", {"delta": 10}, _counter_reducer, snapshot_path=snap_path
    )
    assert load_snapshot(snap_path).version == 1

    with patch("irysguard.journal.save_snapshot", side_effect=OSError("crash before snapshot")):
        with pytest.raises(OSError, match="crash before snapshot"):
            journal.execute_transaction(
                "op-2", 1, "inc", {"delta": 5}, _counter_reducer, snapshot_path=snap_path
            )

    # Disk snapshot is still at v=1, but journal has op-2 COMMITTED at v=2
    assert load_snapshot(snap_path).version == 1
    assert journal.verify_integrity().current_version == 2

    recovered, uncommitted = journal.recover_state(_counter_reducer, snapshot_path=snap_path)
    assert uncommitted == ()
    assert recovered.version == 2
    assert recovered.state == {"count": 15}
    assert recovered.committed_operation_ids == ["op-1", "op-2"]


def test_split_brain_and_snapshot_position_mismatch_rejected(tmp_path: Path) -> None:
    """Proof 2: Split-brain (snapshot ahead of journal) and hash mismatch raise JournalCorruptionError."""
    j_path = tmp_path / "journal.jsonl"
    journal = Journal(j_path)
    journal.execute_transaction("op-1", 0, "inc", {"delta": 1}, _counter_reducer)
    journal.prepare_operation("op-2", 1, "inc", {"delta": 2})

    # (a) Snapshot claims version=2 when journal is only at committed version=1 (op-2 prepared-only)
    ahead_snap = StateSnapshot(
        version=2,
        state={"count": 3},
        last_operation_id="op-2",
        last_record_hash=journal.verify_integrity().head_hash,
        committed_operation_ids=["op-1", "op-2"],
    )
    with pytest.raises(JournalCorruptionError, match="Split-brain"):
        journal.recover_state(_counter_reducer, snapshot=ahead_snap)

    # (b) Snapshot has valid version=1, but mismatched/uncommitted last_record_hash
    bad_hash_snap = StateSnapshot(
        version=1,
        state={"count": 1},
        last_operation_id="op-1",
        last_record_hash="a" * 64,
        committed_operation_ids=["op-1"],
    )
    with pytest.raises(JournalCorruptionError, match="last_record_hash mismatch"):
        journal.recover_state(_counter_reducer, snapshot=bad_hash_snap)


def test_dangling_prepared_abort_and_retry(tmp_path: Path) -> None:
    """Proof 3: Reducer exception aborts cleanly; dangling prepared-only is reported, not auto-applied."""
    j_path = tmp_path / "journal.jsonl"
    snap_path = tmp_path / "state.json"
    journal = Journal(j_path)

    journal.execute_transaction(
        "op-1", 0, "inc", {"delta": 3}, _counter_reducer, snapshot_path=snap_path
    )

    def failing_reducer(state: dict, payload: dict) -> tuple[dict, dict]:
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        journal.execute_transaction(
            "op-2", 1, "inc", {"delta": 4}, failing_reducer, snapshot_path=snap_path
        )

    # Aborted cleanly: current_version stays 1, subsequent op succeeds
    inspection = journal.verify_integrity()
    assert inspection.current_version == 1
    assert inspection.prepared_uncommitted == ()

    res = journal.execute_transaction(
        "op-3", 1, "inc", {"delta": 7}, _counter_reducer, snapshot_path=snap_path
    )
    assert res.status == "committed"
    assert res.version == 2
    assert load_snapshot(snap_path).state == {"count": 10}

    # Dangling prepared-only (no abort yet) is explicitly reported and not auto-applied
    journal.prepare_operation("op-4", 2, "inc", {"delta": 100})
    recovered, uncommitted = journal.recover_state(_counter_reducer, snapshot_path=snap_path)
    assert recovered.version == 2
    assert recovered.state == {"count": 10}
    assert [r.operation_id for r in uncommitted] == ["op-4"]

    # Explicit abort clears it
    abort_res = journal.abort_operation("op-4", reason="manual cleanup")
    assert abort_res.status == "aborted"
    assert abort_res.version == 2
    assert journal.verify_integrity().prepared_uncommitted == ()


def test_four_process_occ_concurrency_and_snapshot_consistency(tmp_path: Path) -> None:
    """Proof 4: 4 processes incrementing with OCC retries never lose updates or lag snapshot."""
    j_path = tmp_path / "journal.jsonl"
    snap_path = tmp_path / "state.json"
    increments_per_worker = 5

    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(processes=4) as pool:
        counts = pool.starmap(
            _worker_occ_retry_loop,
            [(str(j_path), str(snap_path), wid, increments_per_worker) for wid in range(4)],
        )

    total_ops = sum(counts)
    assert total_ops == 4 * increments_per_worker

    inspection = Journal(j_path).verify_integrity()
    snap = load_snapshot(snap_path)
    assert inspection.current_version == total_ops
    assert snap.version == inspection.current_version
    assert snap.state == {"count": total_ops}


def test_orphan_committed_record_detected(tmp_path: Path) -> None:
    """Proof 5: An orphan committed record with no matching prepared record raises JournalCorruptionError."""
    j_path = tmp_path / "journal.jsonl"
    journal = Journal(j_path)
    journal.execute_transaction("op-1", 0, "inc", {"delta": 1}, _counter_reducer)

    inspection = journal.verify_integrity()
    payload = {"delta": 2}
    orphan = JournalRecord(
        sequence=inspection.record_count,
        operation_id="op-orphan",
        expected_version=1,
        resulting_version=2,
        operation_type="inc",
        phase="committed",
        payload_hash=compute_payload_hash(payload),
        payload=payload,
        result={"count": 3},
        previous_record_hash=inspection.head_hash,
        current_record_hash=GENESIS_HASH,
    )
    orphan.current_record_hash = compute_record_hash(orphan)
    with open(j_path, "a", encoding="utf-8", newline="\n") as f:
        f.write(canonical_json(orphan.to_dict()) + "\n")

    with pytest.raises(JournalCorruptionError, match="Orphan committed record"):
        journal.verify_integrity()
