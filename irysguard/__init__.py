"""IrysGuard: Transactional reliability layer for stateful agent swarms."""

from .guard import GuardedStateStore
from .journal import (
    FileLock,
    Journal,
    JournalInspection,
    compute_payload_hash,
    compute_record_hash,
    load_snapshot,
    save_snapshot,
)
from .models import (
    GENESIS_HASH,
    DuplicateOperationError,
    IncompleteRecordError,
    JournalCorruptionError,
    JournalRecord,
    OperationResult,
    StateSnapshot,
    VersionConflictError,
)
from .provenance import (
    ProvenanceBatchResult,
    ProvenanceResult,
    ProvenanceStatus,
    ProvenanceVerifier,
)

__all__ = [
    "DuplicateOperationError",
    "FileLock",
    "GENESIS_HASH",
    "GuardedStateStore",
    "IncompleteRecordError",
    "Journal",
    "JournalCorruptionError",
    "JournalInspection",
    "JournalRecord",
    "OperationResult",
    "ProvenanceBatchResult",
    "ProvenanceResult",
    "ProvenanceStatus",
    "ProvenanceVerifier",
    "StateSnapshot",
    "VersionConflictError",
    "compute_payload_hash",
    "compute_record_hash",
    "load_snapshot",
    "save_snapshot",
]
