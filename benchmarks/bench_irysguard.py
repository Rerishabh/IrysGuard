"""Reproducible benchmark suite comparing IrysGuard against an unguarded baseline.

Usage:
    python benchmarks/bench_irysguard.py
"""

from __future__ import annotations

import json
import multiprocessing
import platform
import random
import statistics
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from unittest.mock import patch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from irysguard import GuardedStateStore, Journal, VersionConflictError  # noqa: E402

SEED = 20261225
RESULTS_PATH = Path(__file__).resolve().parent / "results.json"


def _counter_reducer(state: dict[str, Any], payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    next_val = int(state.get("count", 0)) + int(payload.get("delta", 1))
    return {"count": next_val}, {"count": next_val}


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    if f == c:
        return sorted_vals[f]
    return sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)


def _latency_stats_ms(latencies_ns: list[int]) -> dict[str, float]:
    ms = sorted(v / 1_000_000.0 for v in latencies_ns)
    total_ms = sum(ms)
    ops_per_sec = (len(ms) / (total_ms / 1000.0)) if total_ms > 0 else 0.0
    return {
        "count": len(ms),
        "total_ms": round(total_ms, 3),
        "ops_per_sec": round(ops_per_sec, 2),
        "mean_ms": round(statistics.fmean(ms), 4) if ms else 0.0,
        "p50_ms": round(_percentile(ms, 50), 4),
        "p95_ms": round(_percentile(ms, 95), 4),
        "p99_ms": round(_percentile(ms, 99), 4),
    }


def _unguarded_rmw_increment(state_path: Path, delta: int = 1) -> int:
    """Baseline unguarded read-modify-write without locking, OCC, or atomic replace."""
    if state_path.exists():
        data = json.loads(state_path.read_text(encoding="utf-8"))
    else:
        data = {"count": 0}
    data["count"] = int(data.get("count", 0)) + delta
    state_path.write_text(json.dumps(data), encoding="utf-8")
    return data["count"]


# ---------------------------------------------------------------------------
# 1. Write Latency Overhead
# ---------------------------------------------------------------------------

def bench_write_latency(batch_sizes: tuple[int, ...] = (50, 200)) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for n in batch_sizes:
        batch_key = f"batch_{n}"
        results[batch_key] = {}

        # Baseline: unguarded read-modify-write
        with tempfile.TemporaryDirectory(prefix="irys_bench_base_") as tmp:
            state_path = Path(tmp) / "state.json"
            lat_ns: list[int] = []
            for _ in range(n):
                t0 = time.perf_counter_ns()
                _unguarded_rmw_increment(state_path, 1)
                lat_ns.append(time.perf_counter_ns() - t0)
            final_val = json.loads(state_path.read_text(encoding="utf-8"))["count"]
            assert final_val == n
            results[batch_key]["unguarded_baseline"] = _latency_stats_ms(lat_ns)

        # IrysGuard with checkpoint_every=1 and checkpoint_every=10
        for cp in (1, 10):
            with tempfile.TemporaryDirectory(prefix=f"irys_bench_cp{cp}_") as tmp:
                store = GuardedStateStore(tmp, _counter_reducer, checkpoint_every=cp)
                lat_ns = []
                for i in range(n):
                    t0 = time.perf_counter_ns()
                    res = store.execute(f"op-{i}", i, "inc", {"delta": 1})
                    lat_ns.append(time.perf_counter_ns() - t0)
                    assert res.status == "committed"
                assert store.get_version() == n
                assert store.get_state()["count"] == n
                store.verify()
                results[batch_key][f"irysguard_cp{cp}"] = _latency_stats_ms(lat_ns)

    return results


# ---------------------------------------------------------------------------
# 2. Crash-Injection Survival Rate
# ---------------------------------------------------------------------------

def bench_crash_survival(num_trials: int = 50, ops_per_trial: int = 8) -> dict[str, Any]:
    rng = random.Random(SEED)
    crash_steps = [rng.randint(1, ops_per_trial) for _ in range(num_trials)]

    irys_trials: list[dict[str, Any]] = []
    base_trials: list[dict[str, Any]] = []

    for trial_idx, crash_step in enumerate(crash_steps):
        # --- IrysGuard trial ---
        with tempfile.TemporaryDirectory(prefix="irys_crash_guard_") as tmp:
            store = GuardedStateStore(tmp, _counter_reducer, checkpoint_every=1)
            for step in range(1, crash_step):
                store.execute(f"op-{step}", step - 1, "inc", {"delta": 1})

            with patch("irysguard.journal.save_snapshot", side_effect=OSError("injected crash")):
                try:
                    store.execute(f"op-{crash_step}", crash_step - 1, "inc", {"delta": 1})
                except OSError:
                    pass

            # Independent restart & recovery
            restarted = GuardedStateStore(tmp, _counter_reducer, checkpoint_every=1)
            corrupted = False
            try:
                recovered, uncommitted = restarted.recover(persist_snapshot=True)
                restarted.verify()
                recovered_count = int(recovered.state.get("count", 0))
                ok = recovered.version == crash_step and recovered_count == crash_step and not uncommitted
            except Exception:
                corrupted = True
                recovered_count = 0
                ok = False

            lost = max(0, crash_step - recovered_count)
            irys_trials.append({
                "trial": trial_idx,
                "crash_step": crash_step,
                "committed_ops": crash_step,
                "recovered_ops": recovered_count,
                "lost_ops": lost,
                "corrupted": corrupted,
                "recovered_ok": ok,
            })

        # --- Unguarded baseline trial (no retry, no repair) ---
        with tempfile.TemporaryDirectory(prefix="irys_crash_base_") as tmp:
            state_path = Path(tmp) / "state.json"
            for step in range(1, crash_step):
                _unguarded_rmw_increment(state_path, 1)

            # Simulate interrupted non-atomic write_text() at crash_step
            partial = '{"count": '
            state_path.write_text(partial, encoding="utf-8")

            corrupted = False
            recovered_count = 0
            try:
                data = json.loads(state_path.read_text(encoding="utf-8"))
                recovered_count = int(data.get("count", 0))
            except Exception:
                corrupted = True

            lost = max(0, crash_step - recovered_count)
            base_trials.append({
                "trial": trial_idx,
                "crash_step": crash_step,
                "committed_ops": crash_step,
                "recovered_ops": recovered_count,
                "lost_ops": lost,
                "corrupted": corrupted,
                "recovered_ok": (not corrupted and recovered_count == crash_step),
            })

    def _summarize(trials: list[dict[str, Any]]) -> dict[str, Any]:
        total_committed = sum(t["committed_ops"] for t in trials)
        total_lost = sum(t["lost_ops"] for t in trials)
        corrupted_count = sum(1 for t in trials if t["corrupted"])
        ok_count = sum(1 for t in trials if t["recovered_ok"])
        return {
            "trials": len(trials),
            "recovery_success_count": ok_count,
            "recovery_success_rate_pct": round(ok_count / len(trials) * 100.0, 2),
            "total_committed_ops": total_committed,
            "total_lost_ops": total_lost,
            "corrupted_state_count": corrupted_count,
        }

    return {
        "definitions": {
            "committed_operation": "Operation durably recorded in journal (IrysGuard) or attempted as the active write (baseline) at crash_step.",
            "recovered_operation": "Committed operation present in verified recovered state after restart.",
            "lost_operation": "Committed operation missing from recovered state.",
            "corrupted_state": "State file failing JSON parsing, schema validation, or hash-chain verification.",
        },
        "irysguard": _summarize(irys_trials),
        "unguarded_baseline": _summarize(base_trials),
        "irysguard_trials": irys_trials,
        "unguarded_baseline_trials": base_trials,
    }


# ---------------------------------------------------------------------------
# 3. Concurrent Multi-Process Lost-Update Rate
# ---------------------------------------------------------------------------

def _mp_irysguard_worker(state_dir_str: str, worker_id: int, increments: int) -> dict[str, int]:
    store = GuardedStateStore(state_dir_str, _counter_reducer, checkpoint_every=1, lock_timeout=15.0)
    committed = 0
    conflicts = 0
    for i in range(increments):
        op_id = f"w{worker_id}-op-{i}"
        while True:
            expected_v = store.get_version()
            try:
                res = store.execute(op_id, expected_v, "inc", {"delta": 1})
                if res.status == "committed":
                    committed += 1
                break
            except VersionConflictError:
                conflicts += 1
    return {"worker_id": worker_id, "committed": committed, "conflicts": conflicts}


def _mp_unguarded_worker(state_path_str: str, worker_id: int, increments: int) -> dict[str, int]:
    state_path = Path(state_path_str)
    completed = 0
    errors = 0
    for _ in range(increments):
        try:
            if state_path.exists():
                raw = state_path.read_text(encoding="utf-8")
                data = json.loads(raw)
            else:
                data = {"count": 0}
            data["count"] = int(data.get("count", 0)) + 1
            state_path.write_text(json.dumps(data), encoding="utf-8")
            completed += 1
        except Exception:
            errors += 1
    return {"worker_id": worker_id, "completed": completed, "errors": errors}


def bench_concurrent_lost_updates(
    num_processes: int = 4,
    increments_per_process: int = 25,
) -> dict[str, Any]:
    intended_total = num_processes * increments_per_process
    ctx = multiprocessing.get_context("spawn")

    # IrysGuard with OCC retries
    with tempfile.TemporaryDirectory(prefix="irys_mp_guard_") as tmp:
        t0 = time.perf_counter()
        with ctx.Pool(processes=num_processes) as pool:
            worker_stats = pool.starmap(
                _mp_irysguard_worker,
                [(tmp, wid, increments_per_process) for wid in range(num_processes)],
            )
        elapsed_s = time.perf_counter() - t0
        store = GuardedStateStore(tmp, _counter_reducer, checkpoint_every=1)
        inspection = store.verify()
        final_count = int(store.get_state().get("count", 0))
        lost = intended_total - final_count
        irys_res = {
            "intended_updates": intended_total,
            "final_counter": final_count,
            "journal_version": inspection.current_version,
            "lost_updates": lost,
            "lost_update_pct": round(lost / intended_total * 100.0, 2),
            "wall_clock_s": round(elapsed_s, 3),
            "total_occ_retries": sum(w["conflicts"] for w in worker_stats),
            "workers": worker_stats,
        }

    # Unguarded read-modify-write baseline
    with tempfile.TemporaryDirectory(prefix="irys_mp_base_") as tmp:
        state_path = Path(tmp) / "state.json"
        state_path.write_text(json.dumps({"count": 0}), encoding="utf-8")
        t0 = time.perf_counter()
        with ctx.Pool(processes=num_processes) as pool:
            base_workers = pool.starmap(
                _mp_unguarded_worker,
                [(str(state_path), wid, increments_per_process) for wid in range(num_processes)],
            )
        elapsed_s = time.perf_counter() - t0
        corrupted = False
        try:
            final_count = int(json.loads(state_path.read_text(encoding="utf-8")).get("count", 0))
        except Exception:
            final_count = 0
            corrupted = True
        lost = intended_total - final_count
        base_res = {
            "intended_updates": intended_total,
            "final_counter": final_count,
            "corrupted": corrupted,
            "lost_updates": lost,
            "lost_update_pct": round(lost / intended_total * 100.0, 2),
            "wall_clock_s": round(elapsed_s, 3),
            "workers": base_workers,
        }

    return {
        "num_processes": num_processes,
        "increments_per_process": increments_per_process,
        "irysguard": irys_res,
        "unguarded_baseline": base_res,
    }


def main() -> None:
    report: dict[str, Any] = {
        "metadata": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "os_name": platform.system(),
            "seed": SEED,
            "parameters": {
                "latency_batch_sizes": [50, 200],
                "crash_trials": 50,
                "crash_ops_per_trial": 8,
                "concurrent_processes": 4,
                "concurrent_increments_per_process": 25,
            },
            "note": "Sample sizes are engineering benchmarks and are not claimed as statistically significant across all workloads.",
        },
        "write_latency": bench_write_latency((50, 200)),
        "crash_survival": bench_crash_survival(num_trials=50, ops_per_trial=8),
        "concurrent_lost_updates": bench_concurrent_lost_updates(num_processes=4, increments_per_process=25),
    }

    RESULTS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=== IrysGuard Benchmark Suite ===")
    print(f"Python: {report['metadata']['python_version']} | OS: {report['metadata']['platform']} | Seed: {SEED}\n")

    print("1. Write Latency Overhead:")
    for batch_name, impls in report["write_latency"].items():
        print(f"  [{batch_name}]")
        for impl, s in impls.items():
            print(
                f"    {impl:<20} total={s['total_ms']:8.2f} ms | "
                f"throughput={s['ops_per_sec']:8.1f} ops/s | "
                f"p50={s['p50_ms']:7.3f} ms | p95={s['p95_ms']:7.3f} ms | p99={s['p99_ms']:7.3f} ms"
            )

    print("\n2. Crash-Injection Survival Rate (50 trials, 8 ops/trial):")
    for impl in ("irysguard", "unguarded_baseline"):
        s = report["crash_survival"][impl]
        print(
            f"  {impl:<20} recovered={s['recovery_success_count']}/{s['trials']} "
            f"({s['recovery_success_rate_pct']:.1f}%) | "
            f"lost_ops={s['total_lost_ops']}/{s['total_committed_ops']} | "
            f"corrupted={s['corrupted_state_count']}"
        )

    print("\n3. Concurrent Multi-Process Lost-Update Rate (4 processes x 25 increments = 100):")
    ig = report["concurrent_lost_updates"]["irysguard"]
    ub = report["concurrent_lost_updates"]["unguarded_baseline"]
    print(
        f"  {'irysguard':<20} final={ig['final_counter']}/{ig['intended_updates']} | "
        f"journal_v={ig['journal_version']} | lost={ig['lost_updates']} ({ig['lost_update_pct']}%) | "
        f"occ_retries={ig['total_occ_retries']} | time={ig['wall_clock_s']}s"
    )
    print(
        f"  {'unguarded_baseline':<20} final={ub['final_counter']}/{ub['intended_updates']} | "
        f"corrupted={ub['corrupted']} | lost={ub['lost_updates']} ({ub['lost_update_pct']}%) | "
        f"time={ub['wall_clock_s']}s"
    )
    print(f"\nSaved machine-readable report to: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
