"""Typed, validated data models and exceptions for IrysGuard."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal

GENESIS_HASH: str = "0" * 64
VALID_PHASES: frozenset[str] = frozenset({"prepared", "committed", "aborted"})
VALID_RESULT_STATUSES: frozenset[str] = frozenset({"committed", "duplicate", "aborted"})

OperationPhase = Literal["prepared", "committed", "aborted"]
OperationStatus = Literal["committed", "duplicate", "aborted"]


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


class VersionConflictError(Exception):
    """Raised when an operation's expected version does not match the current state version."""

    def __init__(
        self,
        expected_version: int,
        actual_version: int,
        operation_id: str | None = None,
    ) -> None:
        self.expected_version = expected_version
        self.actual_version = actual_version
        self.operation_id = operation_id
        op_info = f" for operation '{operation_id}'" if operation_id else ""
        super().__init__(
            f"Version conflict{op_info}: expected version {expected_version}, "
            f"actual version {actual_version}"
        )


class JournalCorruptionError(Exception):
    """Raised when the journal contains malformed data or a broken hash chain."""


class IncompleteRecordError(JournalCorruptionError):
    """Raised when the final journal record is truncated or missing its newline terminator."""

    def __init__(self, message: str, valid_bytes: int) -> None:
        self.valid_bytes = valid_bytes
        super().__init__(message)


class DuplicateOperationError(Exception):
    """Raised when an operation ID has already been prepared or committed."""

    def __init__(self, operation_id: str, phase: str) -> None:
        self.operation_id = operation_id
        self.phase = phase
        super().__init__(f"Operation '{operation_id}' already exists in phase '{phase}'")


@dataclass(slots=True)
class JournalRecord:
    """Immutable-by-convention record in the hash-chained write-ahead journal.

    The transaction protocol distinguishes ``prepared`` records (intent logged
    durably before state mutation), ``committed`` records (durable commit marker
    written after deterministic reduction, before snapshot replacement), and
    ``aborted`` records (explicitly clearing an uncommitted prepared operation).
    """

    operation_id: str
    expected_version: int
    resulting_version: int
    operation_type: str
    payload_hash: str
    previous_record_hash: str
    current_record_hash: str
    timestamp: str = field(default_factory=utc_now_iso)
    phase: OperationPhase = "committed"
    sequence: int = 0
    payload: dict[str, Any] = field(default_factory=dict)
    result: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.operation_id, str) or not self.operation_id.strip():
            raise ValueError("operation_id must be a non-empty string")
        if not isinstance(self.operation_type, str) or not self.operation_type.strip():
            raise ValueError("operation_type must be a non-empty string")
        if self.phase not in VALID_PHASES:
            raise ValueError(f"phase must be one of {sorted(VALID_PHASES)}, got {self.phase!r}")
        if self.expected_version < 0:
            raise ValueError("expected_version must be >= 0")
        if self.phase in ("prepared", "committed"):
            if self.resulting_version <= self.expected_version:
                raise ValueError(
                    "resulting_version must be > expected_version for prepared/committed records"
                )
        elif self.resulting_version != self.expected_version:
            raise ValueError("resulting_version must equal expected_version for aborted records")
        if self.sequence < 0:
            raise ValueError("sequence must be >= 0")
        if not isinstance(self.payload, dict):
            raise ValueError("payload must be a dict")
        if not isinstance(self.result, dict):
            raise ValueError("result must be a dict")
        if not isinstance(self.payload_hash, str) or len(self.payload_hash) != 64:
            raise ValueError("payload_hash must be a 64-character hex SHA-256 digest")
        if not isinstance(self.previous_record_hash, str) or len(self.previous_record_hash) != 64:
            raise ValueError("previous_record_hash must be a 64-character hex SHA-256 digest")
        if not isinstance(self.current_record_hash, str) or len(self.current_record_hash) != 64:
            raise ValueError("current_record_hash must be a 64-character hex SHA-256 digest")

    def body_for_hashing(self) -> dict[str, Any]:
        """Return the canonical record dictionary excluding ``current_record_hash``."""
        return {
            "sequence": self.sequence,
            "operation_id": self.operation_id,
            "expected_version": self.expected_version,
            "resulting_version": self.resulting_version,
            "operation_type": self.operation_type,
            "phase": self.phase,
            "payload_hash": self.payload_hash,
            "payload": self.payload,
            "result": self.result,
            "previous_record_hash": self.previous_record_hash,
            "timestamp": self.timestamp,
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize the record to a JSON-compatible dictionary."""
        data = self.body_for_hashing()
        data["current_record_hash"] = self.current_record_hash
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> JournalRecord:
        """Deserialize and validate a JournalRecord from a dictionary."""
        required = {
            "sequence",
            "operation_id",
            "expected_version",
            "resulting_version",
            "operation_type",
            "phase",
            "payload_hash",
            "previous_record_hash",
            "current_record_hash",
            "timestamp",
        }
        missing = required - set(data.keys())
        if missing:
            raise JournalCorruptionError(f"Missing required journal fields: {sorted(missing)}")
        try:
            return cls(
                sequence=int(data["sequence"]),
                operation_id=str(data["operation_id"]),
                expected_version=int(data["expected_version"]),
                resulting_version=int(data["resulting_version"]),
                operation_type=str(data["operation_type"]),
                phase=data["phase"],
                payload_hash=str(data["payload_hash"]),
                payload=dict(data.get("payload") or {}),
                result=dict(data.get("result") or {}),
                previous_record_hash=str(data["previous_record_hash"]),
                current_record_hash=str(data["current_record_hash"]),
                timestamp=str(data["timestamp"]),
            )
        except (TypeError, ValueError) as exc:
            raise JournalCorruptionError(f"Invalid journal record data: {exc}") from exc


@dataclass(slots=True)
class StateSnapshot:
    """Point-in-time state snapshot paired with journal chain metadata."""

    version: int
    state: dict[str, Any]
    last_operation_id: str | None = None
    last_record_hash: str = GENESIS_HASH
    committed_operation_ids: list[str] = field(default_factory=list)
    timestamp: str = field(default_factory=utc_now_iso)
    snapshot_hash: str = ""

    def __post_init__(self) -> None:
        if self.version < 0:
            raise ValueError("version must be >= 0")
        if not isinstance(self.state, dict):
            raise ValueError("state must be a dict")
        if not isinstance(self.last_record_hash, str) or len(self.last_record_hash) != 64:
            raise ValueError("last_record_hash must be a 64-character hex SHA-256 digest")

    def body_for_hashing(self) -> dict[str, Any]:
        """Return canonical snapshot body excluding ``snapshot_hash``."""
        return {
            "version": self.version,
            "state": self.state,
            "last_operation_id": self.last_operation_id,
            "last_record_hash": self.last_record_hash,
            "committed_operation_ids": list(self.committed_operation_ids),
            "timestamp": self.timestamp,
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize snapshot to a JSON-compatible dictionary."""
        data = self.body_for_hashing()
        data["snapshot_hash"] = self.snapshot_hash
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StateSnapshot:
        """Deserialize and validate a StateSnapshot from a dictionary."""
        if not isinstance(data, dict):
            raise JournalCorruptionError("Snapshot root must be a JSON object")
        for key in ("version", "state", "last_record_hash", "timestamp"):
            if key not in data:
                raise JournalCorruptionError(f"Missing required snapshot field: {key}")
        try:
            return cls(
                version=int(data["version"]),
                state=dict(data["state"]),
                last_operation_id=data.get("last_operation_id"),
                last_record_hash=str(data["last_record_hash"]),
                committed_operation_ids=list(data.get("committed_operation_ids") or []),
                timestamp=str(data["timestamp"]),
                snapshot_hash=str(data.get("snapshot_hash", "")),
            )
        except (TypeError, ValueError) as exc:
            raise JournalCorruptionError(f"Invalid snapshot data: {exc}") from exc


@dataclass(slots=True)
class OperationResult:
    """Outcome of a journaled operation execution."""

    operation_id: str
    status: OperationStatus
    version: int
    record_hash: str
    result: dict[str, Any] = field(default_factory=dict)
    replayed: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.operation_id, str) or not self.operation_id.strip():
            raise ValueError("operation_id must be a non-empty string")
        if self.status not in VALID_RESULT_STATUSES:
            raise ValueError(
                f"status must be one of {sorted(VALID_RESULT_STATUSES)}, got {self.status!r}"
            )
        if self.version < 0:
            raise ValueError("version must be >= 0")
