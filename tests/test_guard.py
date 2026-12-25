"""Automated tests for GuardedStateStore (guard.py)."""

from __future__ import annotations

import threading
from pathlib import Path
from unittest.mock import patch

import pytest

from irysguard import GuardedStateStore, VersionConflictError, load_snapshot


def _board_reducer(state: dict, payload: dict) -> tuple[dict, dict]:
    """Deterministic reducer managing nested lists and dicts."""
    entries = list(state.get("entries", []))
    meta = dict(state.get("meta", {}))
    op_entries = payload.get("entries", [])
    entries.extend(op_entries)
    if "tag" in payload:
        tags = list(meta.get("tags", []))
        tags.append(payload["tag"])
        meta["tags"] = tags
    new_state = {"entries": entries, "meta": meta}
    return new_state, {"added": len(op_entries), "total": len(entries)}


def test_initial_operation_without_existing_snapshot(tmp_path: Path) -> None:
    store = GuardedStateStore(tmp_path, _board_reducer)
    assert store.get_version() == 0
    assert store.get_state() == {}
    assert not store.snapshot_path.exists()

    res = store.execute("op-1", 0, "add_entries", {"entries": [{"id": "e1"}], "tag": "t1"})
    assert res.status == "committed"
    assert res.version == 1
    assert res.result == {"added": 1, "total": 1}
    assert store.get_version() == 1
    assert store.get_state() == {"entries": [{"id": "e1"}], "meta": {"tags": ["t1"]}}
    assert store.snapshot_path.exists()


def test_occ_version_conflict_on_stale_expected_version(tmp_path: Path) -> None:
    store = GuardedStateStore(tmp_path, _board_reducer)
    store.execute("op-1", 0, "add_entries", {"entries": [{"id": "e1"}]})

    with pytest.raises(VersionConflictError) as exc_info:
        store.execute("op-2", 0, "add_entries", {"entries": [{"id": "e2"}]})
    assert exc_info.value.expected_version == 0
    assert exc_info.value.actual_version == 1
    assert store.get_version() == 1


def test_idempotency_replay_returns_persisted_result(tmp_path: Path) -> None:
    calls = 0

    def counting_reducer(state: dict, payload: dict) -> tuple[dict, dict]:
        nonlocal calls
        calls += 1
        return _board_reducer(state, payload)

    store = GuardedStateStore(tmp_path, counting_reducer)
    first = store.execute("op-1", 0, "add_entries", {"entries": [{"id": "e1"}]})
    second = store.execute("op-1", 0, "add_entries", {"entries": [{"id": "e1"}]})

    assert first.status == "committed"
    assert second.status == "duplicate"
    assert second.version == 1
    assert second.record_hash == first.record_hash
    assert second.result == {"added": 1, "total": 1}
    assert calls == 1
    assert store.get_version() == 1


def test_duplicate_retry_after_failed_snapshot_write(tmp_path: Path) -> None:
    store = GuardedStateStore(tmp_path, _board_reducer)

    with patch("irysguard.journal.save_snapshot", side_effect=OSError("disk error")):
        with pytest.raises(OSError, match="disk error"):
            store.execute("op-1", 0, "add_entries", {"entries": [{"id": "e1"}]})

    assert not store.snapshot_path.exists()
    assert store.get_version() == 1

    # Retrying the same operation_id returns duplicate with persisted result without re-applying
    retry = store.execute("op-1", 0, "add_entries", {"entries": [{"id": "e1"}]})
    assert retry.status == "duplicate"
    assert retry.version == 1
    assert retry.result == {"added": 1, "total": 1}
    assert store.get_state() == {"entries": [{"id": "e1"}], "meta": {}}


def test_multithreaded_contention_with_occ_retries(tmp_path: Path) -> None:
    store = GuardedStateStore(tmp_path, _board_reducer)
    num_threads = 6
    ops_per_thread = 5
    errors: list[Exception] = []

    def worker(tid: int) -> None:
        try:
            for i in range(ops_per_thread):
                op_id = f"t{tid}-op-{i}"
                while True:
                    v = store.get_version()
                    try:
                        store.execute(op_id, v, "add_entries", {"entries": [{"id": op_id}]})
                        break
                    except VersionConflictError:
                        continue
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(tid,)) for tid in range(num_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    expected_total = num_threads * ops_per_thread
    assert store.get_version() == expected_total
    state = store.get_state()
    assert len(state["entries"]) == expected_total
    assert load_snapshot(store.snapshot_path).version == expected_total


def test_checkpoint_every_n_commits_and_recovery(tmp_path: Path) -> None:
    store = GuardedStateStore(tmp_path, _board_reducer, checkpoint_every=3)

    store.execute("op-1", 0, "add", {"entries": [{"id": "e1"}]})
    store.execute("op-2", 1, "add", {"entries": [{"id": "e2"}]})
    assert not store.snapshot_path.exists()

    store.execute("op-3", 2, "add", {"entries": [{"id": "e3"}]})
    assert store.snapshot_path.exists()
    assert load_snapshot(store.snapshot_path).version == 3

    store.execute("op-4", 3, "add", {"entries": [{"id": "e4"}]})
    assert load_snapshot(store.snapshot_path).version == 3
    assert store.get_version() == 4
    assert len(store.get_state()["entries"]) == 4

    recovered, uncommitted = store.recover(persist_snapshot=True)
    assert uncommitted == ()
    assert recovered.version == 4
    assert len(recovered.state["entries"]) == 4
    assert load_snapshot(store.snapshot_path).version == 4


def test_get_state_deepcopy_isolation(tmp_path: Path) -> None:
    store = GuardedStateStore(tmp_path, _board_reducer)
    store.execute("op-1", 0, "add", {"entries": [{"id": "e1", "nested": [1, 2]}], "tag": "init"})

    state_copy = store.get_state()
    state_copy["entries"][0]["nested"].append(999)
    state_copy["meta"]["tags"].append("mutated")

    fresh = store.get_state()
    assert fresh == {"entries": [{"id": "e1", "nested": [1, 2]}], "meta": {"tags": ["init"]}}


def test_explicit_crash_recovery_after_commit_snapshot_failure(tmp_path: Path) -> None:
    store = GuardedStateStore(tmp_path, _board_reducer)
    store.execute("op-1", 0, "add", {"entries": [{"id": "e1"}]})

    with patch("irysguard.journal.save_snapshot", side_effect=OSError("power loss")):
        with pytest.raises(OSError, match="power loss"):
            store.execute("op-2", 1, "add", {"entries": [{"id": "e2"}]})

    # Snapshot on disk still at v=1 while journal committed v=2
    assert load_snapshot(store.snapshot_path).version == 1

    # New store instance recovers and persists healed v=2 snapshot
    restarted = GuardedStateStore(tmp_path, _board_reducer)
    recovered, uncommitted = restarted.recover(persist_snapshot=True)
    assert uncommitted == ()
    assert recovered.version == 2
    assert len(recovered.state["entries"]) == 2
    assert load_snapshot(restarted.snapshot_path).version == 2
