"""High-level guarded state store pairing thread locks, WAL-first journal, and snapshots."""

from __future__ import annotations

import copy
import threading
from pathlib import Path
from typing import Any

from .journal import (
    Journal,
    JournalInspection,
    StateReducer,
    load_snapshot,
    save_snapshot,
)
from .models import (
    JournalRecord,
    OperationResult,
    StateSnapshot,
    utc_now_iso,
)


class GuardedStateStore:
    """Thread-safe, process-safe, WAL-first state store with OCC and idempotency.

    Pairs an in-process ``threading.RLock`` with the journal's cross-process
    ``FileLock`` so threads in the same process serialize without polling
    contention, while separate processes coordinate through the OS file lock.
    """

    def __init__(
        self,
        state_dir: str | Path,
        reducer: StateReducer,
        *,
        checkpoint_every: int = 1,
        lock_timeout: float = 10.0,
    ) -> None:
        if checkpoint_every < 1:
            raise ValueError("checkpoint_every must be >= 1")
        self.state_dir = Path(state_dir)
        self.journal_path = self.state_dir / "journal.jsonl"
        self.snapshot_path = self.state_dir / "state.json"
        self.reducer = reducer
        self.checkpoint_every = checkpoint_every
        self._thread_lock = threading.RLock()
        self._journal = Journal(self.journal_path, lock_timeout=lock_timeout)

    def execute(
        self,
        operation_id: str,
        expected_version: int,
        operation_type: str,
        payload: dict[str, Any],
    ) -> OperationResult:
        """Execute a state transition under OCC and idempotency protection.

        - Raises ``VersionConflictError`` if ``expected_version`` is stale.
        - Returns ``OperationResult(status="duplicate")`` with cached ``result``
          if ``operation_id`` was already committed.
        - Checkpoints ``state.json`` atomically every ``checkpoint_every`` commits.
        """
        with self._thread_lock:
            should_checkpoint = ((expected_version + 1) % self.checkpoint_every) == 0
            return self._journal.execute_transaction(
                operation_id=operation_id,
                expected_version=expected_version,
                operation_type=operation_type,
                payload=payload,
                reducer=self.reducer,
                snapshot_path=self.snapshot_path,
                save_snapshot_on_commit=should_checkpoint,
            )

    def get_version(self) -> int:
        """Return the current committed state version from the verified journal."""
        with self._thread_lock:
            return self._journal.verify_integrity().current_version

    def get_snapshot(self) -> StateSnapshot:
        """Return a deep-copied, journal-consistent ``StateSnapshot``."""
        with self._thread_lock:
            recovered, _ = self._journal.recover_state(
                self.reducer, snapshot_path=self.snapshot_path
            )
            return copy.deepcopy(recovered)

    def get_state(self) -> dict[str, Any]:
        """Return a deep copy of the current committed state (isolated from mutations)."""
        return copy.deepcopy(self.get_snapshot().state)

    def recover(
        self, *, persist_snapshot: bool = True
    ) -> tuple[StateSnapshot, tuple[JournalRecord, ...]]:
        """Recover state from snapshot + committed journal and optionally persist snapshot.

        Returns ``(recovered_snapshot, prepared_uncommitted)``. Dangling prepared
        operations are never silently discarded or auto-applied.
        """
        with self._thread_lock:
            recovered, uncommitted = self._journal.recover_state(
                self.reducer, snapshot_path=self.snapshot_path
            )
            if persist_snapshot and recovered.version > 0:
                needs_save = True
                if self.snapshot_path.exists():
                    existing = load_snapshot(self.snapshot_path)
                    if (
                        existing.version == recovered.version
                        and existing.last_record_hash == recovered.last_record_hash
                    ):
                        needs_save = False
                if needs_save:
                    recovered.timestamp = utc_now_iso()
                    save_snapshot(recovered, self.snapshot_path)
            return copy.deepcopy(recovered), uncommitted

    def abort_dangling(
        self,
        operation_id: str | None = None,
        reason: str = "aborted during recovery",
    ) -> list[OperationResult]:
        """Abort a specific dangling prepared operation, or all uncommitted ones."""
        with self._thread_lock:
            if operation_id is not None:
                return [self._journal.abort_operation(operation_id, reason=reason)]
            inspection = self._journal.verify_integrity()
            results: list[OperationResult] = []
            for rec in inspection.prepared_uncommitted:
                results.append(self._journal.abort_operation(rec.operation_id, reason=reason))
            return results

    def verify(self) -> JournalInspection:
        """Verify journal integrity and return the current inspection summary."""
        with self._thread_lock:
            return self._journal.verify_integrity()
