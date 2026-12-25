# IrysGuard

An independent, zero-dependency Python 3.12+ transactional reliability, concurrency control, and deterministic provenance layer for stateful multi-agent blackboards (built for **IRYS Presents Prove & Build, Challenge 02**).

![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue)
![Zero External Dependencies](https://img.shields.io/badge/Dependencies-Stdlib%20Only-green)
![Pytest 34/34 Passing](https://img.shields.io/badge/Pytest-34%2F34%20Passing-brightgreen)
![Windows-tested | POSIX locking implementation](https://img.shields.io/badge/Platform-Windows--tested%20%7C%20POSIX%20locking%20implemented-lightgrey)


## Demo Walkthrough

[![IrysGuard Demo Walkthrough](https://img.youtube.com/vi/skz2jUlNRj4/hqdefault.jpg)](https://youtu.be/skz2jUlNRj4)

**2:57 Technical Walkthrough:** [https://youtu.be/skz2jUlNRj4](https://youtu.be/skz2jUlNRj4) — Covers the failure modes, 8-step WAL-first transaction protocol, zero-LLM `ProvenanceVerifier`, 34/34 passing tests, reproducible Windows 11 NTFS benchmarks (including the `os.fsync()` latency trade-off), and known limitations.


---

## Problem Statement

Stateful multi-agent blackboard architectures—such as the upstream [irys-stateful-swarms/](irys-stateful-swarms/) reference project—coordinate parallel workers, MCP clients, and multi-step reasoning loops over shared JSON state. Without transactional storage guarantees, concurrent or interrupted runs suffer from:

- **Non-atomic snapshots & mid-write corruption**: Interrupted `write_text()` calls leave truncated JSON on disk with no write-ahead log (WAL) to recover from.
- **Silent lost updates**: Multiple processes or MCP tool calls reading and overwriting `state.json` without cross-process locking or optimistic concurrency control (OCC) clobber each other's writes.
- **Non-idempotent retries**: Retried tool calls or worker dispatches duplicate entries and bump state versions twice.
- **Ungrounded citations**: Downstream MCP tools can accept fabricated `source.document` or `source.evidence` strings without deterministic verification against ingested documents.

> **Independence Note:** IrysGuard is an **independent** reliability package developed alongside `irys-stateful-swarms/` (kept completely untouched as a read-only reference). IrysGuard is not merged upstream.

---

## Architecture: WAL-First Transaction Protocol

Every state transition in `GuardedStateStore` executes inside a single `threading.RLock` + cross-process `FileLock` critical section using a two-phase write-ahead journal (`prepared` → `committed` | `aborted`) ordered strictly **before** snapshot replacement:

```text
  Caller: store.execute(op_id, expected_version, op_type, payload)
     │
     ▼
  [1. Acquire RLock + Cross-Process FileLock]
     │
     ▼
  [2. Verify Journal Hash Chain & Validate Snapshot Position]
     │   ├── op_id already COMMITTED? ──▶ Return OperationResult(status="duplicate", result=cached)
     │   ├── expected_version != current_version? ──▶ Raise VersionConflictError
     │   └── snapshot ahead of journal / hash mismatch? ──▶ Raise JournalCorruptionError
     │
     ▼
  [3. Catch-Up Replay (post-snapshot committed records via pure reducer)]
     │
     ▼
  [4. Append PREPARED record + os.fsync()]
     │
     ▼
  [5. Run Pure Deterministic Reducer: new_state, result = reducer(state, payload)]
     │
     ├──(Exception raised)──▶ Append ABORTED record + os.fsync() ──▶ [Release Lock] ──▶ Re-raise
     │
     ▼
  [6. Append COMMITTED record (with result) + os.fsync()]   <-- Durable commit point
     │
     ▼
  [7. Atomic Snapshot (every N commits): temp file -> os.fsync() -> os.replace() (+ POSIX dir fsync)]
     │
     ▼
  [8. Release Lock] ──▶ Return OperationResult(status="committed", version, record_hash, result)
```

---

## Core Modules & API Examples

| Module | Purpose |
| :--- | :--- |
| [irysguard/models.py](irysguard/models.py) | Validated dataclasses (`JournalRecord`, `StateSnapshot`, `OperationResult`) and exceptions (`VersionConflictError`, `JournalCorruptionError`, `IncompleteRecordError`, `DuplicateOperationError`). |
| [irysguard/journal.py](irysguard/journal.py) | Append-only SHA-256 hash-chained JSONL `Journal`, `FileLock` (`msvcrt.locking` on Windows, `fcntl.flock` on POSIX), `save_snapshot` / `load_snapshot`, `truncate_incomplete_tail()`, `abort_operation()`, and `recover_state()`. |
| [irysguard/guard.py](irysguard/guard.py) | High-level `GuardedStateStore` pairing `threading.RLock` with `FileLock`, configurable `checkpoint_every`, `deepcopy`-isolated `get_state()`, `recover()`, and `abort_dangling()`. |
| [irysguard/provenance.py](irysguard/provenance.py) | Zero-LLM deterministic `ProvenanceVerifier` with exact and whitespace-normalized substring matching, optional `case_insensitive` mode, character `span` offsets, and non-mutating `verify_batch()`. |

### `GuardedStateStore` Example

```python
from irysguard import GuardedStateStore, VersionConflictError

def add_entry_reducer(state: dict, payload: dict) -> tuple[dict, dict]:
    entries = list(state.get("entries", []))
    entries.extend(payload.get("entries", []))
    return {"entries": entries}, {"added": len(payload.get("entries", []))}

store = GuardedStateStore("./my_state", add_entry_reducer, checkpoint_every=1)

# Version 0 -> 1
res = store.execute("op-1", expected_version=0, operation_type="add", payload={"entries": [{"id": "e1"}]})
assert res.status == "committed" and res.version == 1

# Idempotent retry returns cached result without re-running reducer
dup = store.execute("op-1", expected_version=0, operation_type="add", payload={"entries": [{"id": "e1"}]})
assert dup.status == "duplicate" and dup.result == {"added": 1}

# Stale version raises VersionConflictError
try:
    store.execute("op-2", expected_version=0, operation_type="add", payload={"entries": [{"id": "e2"}]})
except VersionConflictError as err:
    print(err.expected_version, err.actual_version)  # 0, 1

# Deep-copied state isolation
snapshot_state = store.get_state()
```

### `ProvenanceVerifier` Example

```python
from irysguard import ProvenanceVerifier

docs = {"report.txt": "Summary:\nRevenue was   $10.5M   in Q3 2024."}
verifier = ProvenanceVerifier(docs, case_insensitive=False)

entries = [
    {"id": "e1", "source": {"document": "report.txt", "evidence": "Revenue was $10.5M in Q3 2024."}},
    {"id": "e2", "source": {"document": "report.txt", "evidence": "Revenue was $99M."}},
]

batch = verifier.verify_batch(entries)  # Does not mutate caller's input
assert len(batch.verified) == 1
assert batch.results[0].status == "verified"
assert batch.results[0].span is not None
assert batch.results[1].status == "ungrounded_evidence"
```

---

## Verified Benchmark Results

All benchmarks were executed via `python benchmarks/bench_irysguard.py` and recorded in [benchmarks/results.json](benchmarks/results.json):
- **Environment:** Python `3.12.10` | OS `Windows-11-10.0.26300-SP0` (NTFS) | Seed `20261225`
- **Scope Note:** These results are specific to the tested Windows 11 NTFS environment and synthetic counter workload. Sample sizes are engineering benchmarks and are not claimed as statistically significant across all workloads.

### 1. Write Latency Overhead (Sequential Batches)

| Batch | Implementation | Count | Total (ms) | Throughput (ops/s) | p50 (ms) | p95 (ms) | p99 (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `batch_50` | `unguarded_baseline` | 50 | 930.638 | 53.73 | 19.1932 | 21.7899 | 23.4463 |
| `batch_50` | `irysguard_cp1` | 50 | 3891.160 | 12.85 | 78.3782 | 87.9156 | 90.1725 |
| `batch_50` | `irysguard_cp10` | 50 | 2853.506 | 17.52 | 56.8088 | 73.7659 | 80.4318 |
| `batch_200` | `unguarded_baseline` | 200 | 3004.757 | 66.56 | 17.9187 | 21.8198 | 22.9137 |
| `batch_200` | `irysguard_cp1` | 200 | 19900.692 | 10.05 | 99.9344 | 125.1627 | 127.5844 |
| `batch_200` | `irysguard_cp10` | 200 | 15233.118 | 13.13 | 76.1638 | 102.7243 | 115.0272 |

**Latency vs. Durability Trade-off:** `irysguard_cp1` is slower than `unguarded_baseline` (`p50` 78.38 ms vs. 19.19 ms at 50 ops; 99.93 ms vs. 17.92 ms at 200 ops) because each transaction executes `os.fsync()` on `prepared`, `committed`, and (when checkpointing) `state.json`, alongside $O(N)$ full-journal hash-chain verification. Batching snapshots (`checkpoint_every=10`) reduces per-op latency by ~24–28%.

### 2. Crash-Injection Survival Rate (50 Trials, up to 8 Ops/Trial)

| Implementation | Trials Recovered | Recovery Rate | Committed Ops | Lost Ops | Corrupted States |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `irysguard` | 50 / 50 | 100.0% | 230 | 0 | 0 |
| `unguarded_baseline` | 0 / 50 | 0.0% | 230 | 230 | 50 |

- **Durability Comparison Note:** The unguarded baseline performs direct `state.json` `write_text()` calls with **no** WAL, atomic temp-file swap, or recovery mechanism; this benchmark therefore compares different durability guarantees rather than two equivalent recovery systems.
- **Why 230 Committed Ops (vs. 400):** In [benchmarks/bench_irysguard.py](benchmarks/bench_irysguard.py), each of the 50 trials draws a random crash step $k \in [1, 8]$ from `random.Random(20261225)`. Operations `1..k-1` complete normally and operation `k` is the crash-step operation (committed to the journal before `save_snapshot()` raises `OSError` in IrysGuard, or interrupted mid-`write_text()` in the baseline). Across the 50 seeded trials, $\sum k = 230$.

### 3. Concurrent Multi-Process Lost-Update Rate (4 Processes × 25 Increments)

| Implementation | Intended Updates | Final Counter | Journal Version | Lost Updates | Lost-Update % | Corrupted | OCC Retries | Wall Clock (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `irysguard` | 100 | 100 | 100 | 0 | 0.0% | — | 25 | 10.057 |
| `unguarded_baseline` | 100 | 36 | — | 64 | 64.0% | False | — | 0.908 |

*Note: The 64.0% lost-update rate on the unguarded baseline is specific to this 4-process read-modify-write workload on Windows 11 NTFS.*

---

## Running Tests & Benchmarks

```powershell
# Run full automated test suite (34 tests across models, journal, guard, provenance)
python -m pytest -v

# Run reproducible benchmark suite (writes benchmarks/results.json)
python benchmarks/bench_irysguard.py
```

---

## Known Limitations & Roadmap

1. **$O(N)$ Full-Journal Verification:** `_read_and_verify_unlocked()` verifies the entire `journal.jsonl` hash chain on each transaction, causing per-op latency to grow with journal length (observed as `p50` rising from 78.38 ms at 50 ops to 99.93 ms at 200 ops). **Roadmap:** checkpoint-anchored journal compaction / log rotation.
2. **POSIX Locking Untested:** `FileLock` implements `fcntl.flock` and `_fsync_dir` for POSIX, but has only been tested on Windows 11 (`msvcrt.locking`). **Roadmap:** CI verification on Linux/macOS.
3. **Substring-Only Provenance:** `ProvenanceVerifier` performs exact and whitespace-normalized substring matching; it does not match across ellipses (`...`) or paraphrases.
4. **Scope:** TypeScript MCP (`packages/blackboard-mcp/`) parity and upstream `irys-stateful-swarms/` integration adapters are out of scope for v1.
