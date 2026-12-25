"""Append-only hash-chained journal, cross-process locking, and atomic snapshots.

WAL-First Transaction Protocol
------------------------------
IrysGuard uses a two-phase write-ahead journal (``prepared`` -> ``committed`` |
``aborted``) ordered strictly **before** snapshot replacement under a single
``FileLock`` critical section:

1. **Verify & Validate**: Under an exclusive cross-process ``FileLock``, the
   journal hash chain is verified from genesis and the current ``StateSnapshot``
   (if present) is validated against the committed journal history. Any
   split-brain (snapshot ahead of journal or mismatched ``last_record_hash``)
   raises ``JournalCorruptionError``.
2. **Catch-Up Replay**: Any committed journal records newer than the snapshot
   are replayed deterministically in memory via the pure ``reducer``.
3. **Prepare**: ``expected_version`` is checked against the journal's committed
   version (raising ``VersionConflictError`` on mismatch), duplicate
   ``operation_id`` values are handled idempotently (returning cached ``result``
   for committed operations or raising ``DuplicateOperationError`` for dangling
   prepared ones), and a ``prepared`` record is appended and ``os.fsync()``ed.
4. **Reduce**: ``new_state, result = reducer(state, payload)`` runs in memory.
   If the reducer raises, an ``aborted`` record is appended and ``os.fsync()``ed
   to clear the dangling prepared operation without advancing the version.
5. **Commit (WAL-First)**: A ``committed`` record containing ``result`` is
   appended and ``os.fsync()``ed **before** any snapshot replacement.
6. **Atomic Snapshot**: ``save_snapshot()`` writes to a same-directory temp file,
   calls ``os.fsync()``, atomically replaces the target via ``os.replace()``,
   and fsyncs the parent directory on POSIX.

Failure & Recovery Behavior
---------------------------
- Crash between ``COMMITTED`` and ``save_snapshot()``: ``recover_state()``
  loads the prior snapshot and replays the committed record deterministically.
- Crash after ``PREPARED`` before ``COMMITTED``: ``recover_state()`` explicitly
  returns dangling ``prepared_uncommitted`` records without auto-applying or
  silently discarding them; callers can clear them via ``abort_operation()``.
- Corrupted mid-file records, orphan ``committed``/``aborted`` records, or
  broken SHA-256 chains raise ``JournalCorruptionError``.
- Truncated or newline-incomplete final records raise ``IncompleteRecordError``
  with ``valid_bytes`` for ``truncate_incomplete_tail()``.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

if os.name == "nt":
    import msvcrt
else:
    import fcntl

from .models import (
    GENESIS_HASH,
    DuplicateOperationError,
    IncompleteRecordError,
    JournalCorruptionError,
    JournalRecord,
    OperationResult,
    StateSnapshot,
    VersionConflictError,
    utc_now_iso,
)

StateReducer = Callable[[dict[str, Any], dict[str, Any]], tuple[dict[str, Any], dict[str, Any]]]


def _default_reducer(
    state: dict[str, Any], payload: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    return dict(state), {}


def canonical_json(data: Any) -> str:
    """Serialize *data* deterministically for hashing and JSONL storage."""
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def compute_payload_hash(payload: dict[str, Any]) -> str:
    """Return the SHA-256 hex digest of a canonicalized operation payload."""
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def compute_record_hash(record: JournalRecord) -> str:
    """Return the SHA-256 hex digest of a JournalRecord's canonical body."""
    return hashlib.sha256(
        canonical_json(record.body_for_hashing()).encode("utf-8")
    ).hexdigest()


def compute_snapshot_hash(snapshot: StateSnapshot) -> str:
    """Return the SHA-256 hex digest of a StateSnapshot's canonical body."""
    return hashlib.sha256(
        canonical_json(snapshot.body_for_hashing()).encode("utf-8")
    ).hexdigest()


def _fsync_dir(dir_path: Path) -> None:
    """Fsync a directory entry on POSIX after ``os.replace()``; no-op on Windows."""
    if os.name == "nt":
        return
    flags = os.O_RDONLY
    if hasattr(os, "O_DIRECTORY"):
        flags |= os.O_DIRECTORY
    fd = os.open(str(dir_path), flags)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class FileLock:
    """Cross-process advisory/mandatory file lock compatible with Windows and POSIX.

    On Windows, uses ``msvcrt.locking`` (non-blocking byte-range lock on byte 0)
    with a polling retry loop. On POSIX, uses ``fcntl.flock``.
    """

    def __init__(
        self,
        lock_path: str | Path,
        timeout: float = 10.0,
        poll_interval: float = 0.01,
    ) -> None:
        self.lock_path = Path(lock_path)
        self.timeout = timeout
        self.poll_interval = poll_interval
        self._fd: int | None = None

    @property
    def is_locked(self) -> bool:
        """Return True if this FileLock instance currently holds the OS lock."""
        return self._fd is not None

    def acquire(self) -> None:
        """Acquire the file lock, blocking up to ``self.timeout`` seconds."""
        if self._fd is not None:
            return
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(self.lock_path), os.O_CREAT | os.O_RDWR, 0o666)
        deadline = time.monotonic() + self.timeout
        try:
            if os.name == "nt":
                if os.fstat(fd).st_size == 0:
                    os.write(fd, b"\0")
            while True:
                try:
                    if os.name == "nt":
                        os.lseek(fd, 0, os.SEEK_SET)
                        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                    else:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    self._fd = fd
                    return
                except OSError as exc:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(
                            f"Timed out waiting for lock {self.lock_path} "
                            f"after {self.timeout:.2f}s"
                        ) from exc
                    time.sleep(self.poll_interval)
        except Exception:
            os.close(fd)
            raise

    def release(self) -> None:
        """Release the held file lock and close the underlying descriptor."""
        if self._fd is None:
            return
        fd = self._fd
        self._fd = None
        try:
            if os.name == "nt":
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    def __enter__(self) -> FileLock:
        self.acquire()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.release()


def save_snapshot(snapshot: StateSnapshot, path: str | Path) -> StateSnapshot:
    """Atomically persist a StateSnapshot to *path* using a temp file and ``os.replace()``.

    Computes and embeds ``snapshot.snapshot_hash`` before writing. The temporary
    file is created in the same directory as *path* to guarantee same-filesystem
    atomic replacement, flushed and fsynced, replaced, and followed by a POSIX
    directory fsync where supported.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    snapshot.snapshot_hash = compute_snapshot_hash(snapshot)
    serialized = json.dumps(snapshot.to_dict(), indent=2, sort_keys=True, ensure_ascii=False)

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(serialized)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_path, target)
        tmp_path = None
        _fsync_dir(target.parent)
        return snapshot
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def load_snapshot(path: str | Path, *, verify_hash: bool = True) -> StateSnapshot:
    """Load and validate a StateSnapshot from *path*."""
    target = Path(path)
    raw = target.read_text(encoding="utf-8")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise JournalCorruptionError(f"Corrupted snapshot JSON at {target}: {exc}") from exc

    snapshot = StateSnapshot.from_dict(data)
    if verify_hash and snapshot.snapshot_hash:
        expected = compute_snapshot_hash(snapshot)
        if snapshot.snapshot_hash != expected:
            raise JournalCorruptionError(
                f"Snapshot hash mismatch at {target}: "
                f"expected {expected}, got {snapshot.snapshot_hash}"
            )
    return snapshot


@dataclass(frozen=True, slots=True)
class JournalInspection:
    """Summary of verified journal state and any uncommitted prepared operations."""

    record_count: int
    current_version: int
    head_hash: str
    committed_operation_ids: tuple[str, ...]
    prepared_uncommitted: tuple[JournalRecord, ...]


class Journal:
    """Append-only, hash-chained JSONL journal with WAL-first two-phase transactions."""

    def __init__(
        self,
        journal_path: str | Path,
        lock_path: str | Path | None = None,
        lock_timeout: float = 10.0,
    ) -> None:
        self.journal_path = Path(journal_path)
        self.lock_path = (
            Path(lock_path)
            if lock_path is not None
            else self.journal_path.with_suffix(self.journal_path.suffix + ".lock")
        )
        self.lock_timeout = lock_timeout

    def _lock(self) -> FileLock:
        return FileLock(self.lock_path, timeout=self.lock_timeout)

    def _read_and_verify_unlocked(self) -> list[JournalRecord]:
        if not self.journal_path.exists():
            return []
        raw = self.journal_path.read_bytes()
        if not raw:
            return []

        raw_lines = raw.splitlines(keepends=True)
        records: list[JournalRecord] = []
        expected_prev_hash = GENESIS_HASH
        valid_bytes = 0

        for idx, raw_line in enumerate(raw_lines):
            is_last = idx == len(raw_lines) - 1
            if not raw_line.endswith(b"\n"):
                raise IncompleteRecordError(
                    f"Incomplete final journal record at byte offset {valid_bytes}: "
                    "missing newline terminator",
                    valid_bytes=valid_bytes,
                )

            try:
                line_text = raw_line[:-1].decode("utf-8")
            except UnicodeDecodeError as exc:
                if is_last:
                    raise IncompleteRecordError(
                        f"Incomplete UTF-8 sequence in final journal record: {exc}",
                        valid_bytes=valid_bytes,
                    ) from exc
                raise JournalCorruptionError(
                    f"Invalid UTF-8 in journal record {idx}: {exc}"
                ) from exc

            if not line_text.strip():
                if is_last:
                    raise IncompleteRecordError(
                        f"Blank trailing line at byte offset {valid_bytes}",
                        valid_bytes=valid_bytes,
                    )
                raise JournalCorruptionError(f"Empty line at journal record {idx}")

            try:
                obj = json.loads(line_text)
            except json.JSONDecodeError as exc:
                if is_last:
                    raise IncompleteRecordError(
                        f"Truncated or invalid JSON in final journal record: {exc}",
                        valid_bytes=valid_bytes,
                    ) from exc
                raise JournalCorruptionError(
                    f"Corrupted JSON at journal record {idx}: {exc}"
                ) from exc

            if not isinstance(obj, dict):
                raise JournalCorruptionError(
                    f"Journal record {idx} must be a JSON object, got {type(obj).__name__}"
                )

            record = JournalRecord.from_dict(obj)

            if record.sequence != idx:
                raise JournalCorruptionError(
                    f"Sequence mismatch at index {idx}: got {record.sequence}"
                )
            if record.previous_record_hash != expected_prev_hash:
                raise JournalCorruptionError(
                    f"Broken hash chain at sequence {idx}: expected previous_record_hash "
                    f"{expected_prev_hash}, got {record.previous_record_hash}"
                )

            expected_payload_hash = compute_payload_hash(record.payload)
            if record.payload_hash != expected_payload_hash:
                raise JournalCorruptionError(
                    f"Payload hash mismatch at sequence {idx} (op={record.operation_id})"
                )

            expected_record_hash = compute_record_hash(record)
            if record.current_record_hash != expected_record_hash:
                raise JournalCorruptionError(
                    f"Record hash mismatch at sequence {idx} (op={record.operation_id})"
                )

            records.append(record)
            expected_prev_hash = record.current_record_hash
            valid_bytes += len(raw_line)

        self._inspect_records(records)
        return records

    def read_records(self) -> list[JournalRecord]:
        """Read and cryptographically verify all records in the journal."""
        with self._lock():
            return self._read_and_verify_unlocked()

    def verify_integrity(self) -> JournalInspection:
        """Verify the entire journal hash chain and return a summary inspection."""
        with self._lock():
            records = self._read_and_verify_unlocked()
            return self._inspect_records(records)

    @staticmethod
    def _inspect_records(records: list[JournalRecord]) -> JournalInspection:
        current_version = 0
        head_hash = GENESIS_HASH
        prepared: dict[str, JournalRecord] = {}
        committed_ids: list[str] = []

        for rec in records:
            head_hash = rec.current_record_hash
            if rec.phase == "prepared":
                if rec.operation_id in prepared:
                    raise JournalCorruptionError(
                        f"Duplicate prepared record for operation '{rec.operation_id}' "
                        f"at sequence {rec.sequence}"
                    )
                prepared[rec.operation_id] = rec
            elif rec.phase == "committed":
                prep = prepared.pop(rec.operation_id, None)
                if prep is None:
                    raise JournalCorruptionError(
                        f"Orphan committed record at sequence {rec.sequence} "
                        f"for operation '{rec.operation_id}' without matching prepared record"
                    )
                committed_ids.append(rec.operation_id)
                current_version = rec.resulting_version
            elif rec.phase == "aborted":
                prep = prepared.pop(rec.operation_id, None)
                if prep is None:
                    raise JournalCorruptionError(
                        f"Orphan aborted record at sequence {rec.sequence} "
                        f"for operation '{rec.operation_id}' without matching prepared record"
                    )

        return JournalInspection(
            record_count=len(records),
            current_version=current_version,
            head_hash=head_hash,
            committed_operation_ids=tuple(committed_ids),
            prepared_uncommitted=tuple(prepared.values()),
        )

    @staticmethod
    def _validate_snapshot_against_journal(
        snapshot: StateSnapshot | None,
        records: list[JournalRecord],
        inspection: JournalInspection,
    ) -> StateSnapshot:
        """Validate that *snapshot* aligns with a committed prefix of the journal."""
        if snapshot is None:
            return StateSnapshot(version=0, state={})

        committed_records = [r for r in records if r.phase == "committed"]
        if snapshot.version == 0:
            if (
                snapshot.last_operation_id is not None
                or snapshot.last_record_hash != GENESIS_HASH
                or snapshot.committed_operation_ids
            ):
                raise JournalCorruptionError(
                    "Snapshot at version 0 has non-genesis journal metadata"
                )
            return snapshot

        if snapshot.version > inspection.current_version:
            raise JournalCorruptionError(
                f"Split-brain detected: snapshot version {snapshot.version} is ahead of "
                f"committed journal version {inspection.current_version}"
            )

        match = next(
            (r for r in committed_records if r.resulting_version == snapshot.version),
            None,
        )
        if match is None:
            raise JournalCorruptionError(
                f"Snapshot version {snapshot.version} does not match any committed "
                "journal record"
            )
        if snapshot.last_record_hash != match.current_record_hash:
            raise JournalCorruptionError(
                f"Snapshot last_record_hash mismatch at version {snapshot.version}: "
                f"expected {match.current_record_hash}, got {snapshot.last_record_hash}"
            )
        if (
            snapshot.last_operation_id is not None
            and snapshot.last_operation_id != match.operation_id
        ):
            raise JournalCorruptionError(
                f"Snapshot last_operation_id mismatch at version {snapshot.version}: "
                f"expected {match.operation_id}, got {snapshot.last_operation_id}"
            )

        expected_prefix = [
            r.operation_id for r in committed_records if r.resulting_version <= snapshot.version
        ]
        if list(snapshot.committed_operation_ids) != expected_prefix:
            raise JournalCorruptionError(
                f"Snapshot committed_operation_ids {snapshot.committed_operation_ids} "
                f"do not match committed journal prefix {expected_prefix}"
            )
        return snapshot

    def _append_record_unlocked(self, record: JournalRecord) -> None:
        self.journal_path.parent.mkdir(parents=True, exist_ok=True)
        line = canonical_json(record.to_dict()) + "\n"
        with open(self.journal_path, "a", encoding="utf-8", newline="\n") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())

    def _prepare_unlocked(
        self,
        operation_id: str,
        expected_version: int,
        operation_type: str,
        payload: dict[str, Any],
        *,
        resulting_version: int | None = None,
    ) -> tuple[JournalRecord | None, OperationResult | None]:
        records = self._read_and_verify_unlocked()
        inspection = self._inspect_records(records)

        for rec in records:
            if rec.operation_id == operation_id and rec.phase == "committed":
                return None, OperationResult(
                    operation_id=operation_id,
                    status="duplicate",
                    version=rec.resulting_version,
                    record_hash=rec.current_record_hash,
                    result=dict(rec.result),
                    replayed=False,
                )

        for rec in inspection.prepared_uncommitted:
            if rec.operation_id == operation_id:
                raise DuplicateOperationError(operation_id, "prepared")

        if expected_version != inspection.current_version:
            raise VersionConflictError(
                expected_version=expected_version,
                actual_version=inspection.current_version,
                operation_id=operation_id,
            )

        next_version = (
            resulting_version if resulting_version is not None else expected_version + 1
        )
        payload_copy = dict(payload)
        record = JournalRecord(
            sequence=len(records),
            operation_id=operation_id,
            expected_version=expected_version,
            resulting_version=next_version,
            operation_type=operation_type,
            phase="prepared",
            payload_hash=compute_payload_hash(payload_copy),
            payload=payload_copy,
            previous_record_hash=inspection.head_hash,
            current_record_hash=GENESIS_HASH,
            timestamp=utc_now_iso(),
        )
        record.current_record_hash = compute_record_hash(record)
        self._append_record_unlocked(record)
        return record, None

    def _commit_unlocked(
        self,
        operation_id: str,
        *,
        result: dict[str, Any] | None = None,
    ) -> OperationResult:
        records = self._read_and_verify_unlocked()
        inspection = self._inspect_records(records)

        for rec in records:
            if rec.operation_id == operation_id and rec.phase == "committed":
                return OperationResult(
                    operation_id=operation_id,
                    status="duplicate",
                    version=rec.resulting_version,
                    record_hash=rec.current_record_hash,
                    result=dict(rec.result),
                    replayed=False,
                )

        prep = next(
            (r for r in inspection.prepared_uncommitted if r.operation_id == operation_id),
            None,
        )
        if prep is None:
            raise ValueError(f"Operation '{operation_id}' has not been prepared")

        result_copy = dict(result or {})
        commit_record = JournalRecord(
            sequence=len(records),
            operation_id=prep.operation_id,
            expected_version=prep.expected_version,
            resulting_version=prep.resulting_version,
            operation_type=prep.operation_type,
            phase="committed",
            payload_hash=prep.payload_hash,
            payload=dict(prep.payload),
            result=result_copy,
            previous_record_hash=inspection.head_hash,
            current_record_hash=GENESIS_HASH,
            timestamp=utc_now_iso(),
        )
        commit_record.current_record_hash = compute_record_hash(commit_record)
        self._append_record_unlocked(commit_record)

        return OperationResult(
            operation_id=operation_id,
            status="committed",
            version=commit_record.resulting_version,
            record_hash=commit_record.current_record_hash,
            result=result_copy,
            replayed=False,
        )

    def _abort_unlocked(self, operation_id: str, reason: str = "") -> OperationResult:
        records = self._read_and_verify_unlocked()
        inspection = self._inspect_records(records)

        for rec in records:
            if rec.operation_id == operation_id and rec.phase == "committed":
                raise DuplicateOperationError(operation_id, "committed")

        prep = next(
            (r for r in inspection.prepared_uncommitted if r.operation_id == operation_id),
            None,
        )
        if prep is None:
            raise ValueError(f"Operation '{operation_id}' has no pending prepared record")

        abort_payload = {"reason": reason}
        abort_record = JournalRecord(
            sequence=len(records),
            operation_id=prep.operation_id,
            expected_version=prep.expected_version,
            resulting_version=prep.expected_version,
            operation_type=prep.operation_type,
            phase="aborted",
            payload_hash=compute_payload_hash(abort_payload),
            payload=abort_payload,
            result={"reason": reason},
            previous_record_hash=inspection.head_hash,
            current_record_hash=GENESIS_HASH,
            timestamp=utc_now_iso(),
        )
        abort_record.current_record_hash = compute_record_hash(abort_record)
        self._append_record_unlocked(abort_record)

        return OperationResult(
            operation_id=operation_id,
            status="aborted",
            version=inspection.current_version,
            record_hash=abort_record.current_record_hash,
            result={"reason": reason},
            replayed=False,
        )

    def prepare_operation(
        self,
        operation_id: str,
        expected_version: int,
        operation_type: str,
        payload: dict[str, Any],
        *,
        resulting_version: int | None = None,
    ) -> tuple[JournalRecord | None, OperationResult | None]:
        """Durably log a ``prepared`` record after version and idempotency checks."""
        with self._lock():
            return self._prepare_unlocked(
                operation_id=operation_id,
                expected_version=expected_version,
                operation_type=operation_type,
                payload=payload,
                resulting_version=resulting_version,
            )

    def commit_operation(
        self,
        operation_id: str,
        *,
        result: dict[str, Any] | None = None,
    ) -> OperationResult:
        """Durably log a ``committed`` record for a previously prepared operation."""
        with self._lock():
            return self._commit_unlocked(operation_id, result=result)

    def abort_operation(self, operation_id: str, reason: str = "") -> OperationResult:
        """Append and fsync an ``aborted`` record to clear a dangling prepared operation."""
        with self._lock():
            return self._abort_unlocked(operation_id, reason=reason)

    def execute_transaction(
        self,
        operation_id: str,
        expected_version: int,
        operation_type: str,
        payload: dict[str, Any],
        reducer: StateReducer | None = None,
        *,
        snapshot_path: str | Path | None = None,
        save_snapshot_on_commit: bool = True,
        resulting_version: int | None = None,
    ) -> OperationResult:
        """Execute a full WAL-first transaction under a single ``FileLock`` critical section.

        Verifies the journal and optional snapshot, catches up any post-snapshot
        committed records via ``reducer``, prepares durably, runs ``reducer`` in
        memory (aborting durably on exception), commits durably with ``result``,
        and atomically replaces ``snapshot_path`` if provided.
        """
        active_reducer = reducer or _default_reducer
        snap_file = Path(snapshot_path) if snapshot_path is not None else None

        with self._lock():
            records = self._read_and_verify_unlocked()
            inspection = self._inspect_records(records)

            for rec in records:
                if rec.operation_id == operation_id and rec.phase == "committed":
                    return OperationResult(
                        operation_id=operation_id,
                        status="duplicate",
                        version=rec.resulting_version,
                        record_hash=rec.current_record_hash,
                        result=dict(rec.result),
                        replayed=False,
                    )

            disk_snapshot = (
                load_snapshot(snap_file)
                if snap_file is not None and snap_file.exists()
                else None
            )
            base = self._validate_snapshot_against_journal(disk_snapshot, records, inspection)

            current_state = dict(base.state)
            committed_ops = list(base.committed_operation_ids)
            seen_ops = set(committed_ops)
            for rec in records:
                if rec.phase != "committed":
                    continue
                if rec.operation_id in seen_ops or rec.resulting_version <= base.version:
                    continue
                current_state, _ = active_reducer(current_state, dict(rec.payload))
                seen_ops.add(rec.operation_id)
                committed_ops.append(rec.operation_id)

            prep, _ = self._prepare_unlocked(
                operation_id=operation_id,
                expected_version=expected_version,
                operation_type=operation_type,
                payload=payload,
                resulting_version=resulting_version,
            )
            assert prep is not None

            try:
                new_state, op_result = active_reducer(current_state, dict(prep.payload))
            except Exception as exc:
                self._abort_unlocked(operation_id, reason=str(exc))
                raise

            commit_res = self._commit_unlocked(operation_id, result=op_result)
            committed_ops.append(operation_id)

            if snap_file is not None and save_snapshot_on_commit:
                new_snapshot = StateSnapshot(
                    version=commit_res.version,
                    state=dict(new_state),
                    last_operation_id=operation_id,
                    last_record_hash=commit_res.record_hash,
                    committed_operation_ids=committed_ops,
                    timestamp=utc_now_iso(),
                )
                save_snapshot(new_snapshot, snap_file)

            return commit_res

    def truncate_incomplete_tail(self) -> int:
        """Truncate an interrupted trailing record back to the last valid newline boundary.

        Returns the number of bytes removed (0 if the journal is already clean).
        Raises ``JournalCorruptionError`` if corruption exists before the final line.
        """
        with self._lock():
            if not self.journal_path.exists():
                return 0
            try:
                self._read_and_verify_unlocked()
                return 0
            except IncompleteRecordError as exc:
                total_size = self.journal_path.stat().st_size
                with open(self.journal_path, "r+b") as f:
                    f.truncate(exc.valid_bytes)
                    f.flush()
                    os.fsync(f.fileno())
                return total_size - exc.valid_bytes

    def recover_state(
        self,
        reducer: StateReducer,
        snapshot: StateSnapshot | None = None,
        *,
        snapshot_path: str | Path | None = None,
    ) -> tuple[StateSnapshot, tuple[JournalRecord, ...]]:
        """Deterministically recover state from a validated snapshot and committed journal.

        - Validates ``snapshot`` (or loads from ``snapshot_path``) against the
          committed journal history, raising ``JournalCorruptionError`` on any
          split-brain or hash/version mismatch.
        - Replays only post-snapshot ``committed`` records in order via ``reducer``.
        - Never silently discards or auto-applies ``prepared_uncommitted`` records;
          returns them explicitly so the caller can resolve them via ``abort_operation()``.
        """
        with self._lock():
            records = self._read_and_verify_unlocked()
            inspection = self._inspect_records(records)

            if snapshot is None and snapshot_path is not None:
                snap_file = Path(snapshot_path)
                if snap_file.exists():
                    snapshot = load_snapshot(snap_file)

            base = self._validate_snapshot_against_journal(snapshot, records, inspection)

            seen_ops = set(base.committed_operation_ids)
            state = dict(base.state)
            version = base.version
            last_op_id = base.last_operation_id
            last_hash = base.last_record_hash
            committed_ops = list(base.committed_operation_ids)

            for rec in records:
                if rec.phase != "committed":
                    continue
                if rec.operation_id in seen_ops or rec.resulting_version <= version:
                    seen_ops.add(rec.operation_id)
                    continue
                state, _ = reducer(state, dict(rec.payload))
                version = rec.resulting_version
                last_op_id = rec.operation_id
                last_hash = rec.current_record_hash
                seen_ops.add(rec.operation_id)
                committed_ops.append(rec.operation_id)

            recovered = StateSnapshot(
                version=version,
                state=state,
                last_operation_id=last_op_id,
                last_record_hash=last_hash,
                committed_operation_ids=committed_ops,
                timestamp=utc_now_iso(),
            )
            recovered.snapshot_hash = compute_snapshot_hash(recovered)
            return recovered, inspection.prepared_uncommitted
