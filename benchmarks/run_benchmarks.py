"""Empirical benchmark suite for WealthPilot AI."""

import json
import os
from pathlib import Path
import platform
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from wealthpilot.engine.simulator import SimulationEngine
from wealthpilot.models.config import SimulationConfig


def run_case(
    label: str,
    num_accounts: int,
    horizon_months: int,
    seed: int,
    workers: int,
) -> dict:
    print(f"Running benchmark: {label} ...", flush=True)
    cfg = SimulationConfig()
    cfg.simulation.num_accounts = num_accounts
    cfg.simulation.horizon_months = horizon_months
    cfg.simulation.seed = seed
    cfg.simulation.concurrency_workers = workers

    result = SimulationEngine(cfg).run()
    s = result.summary
    print(
        f"  -> {label}: {s.total_runtime_seconds:.3f}s, "
        f"{s.throughput_account_months_per_sec:.2f} acct-mo/s, "
        f"breaches={s.compliance_breaches}",
        flush=True,
    )
    return {
        "label": label,
        "num_accounts": s.num_accounts,
        "horizon_months": s.horizon_months,
        "seed": s.seed,
        "workers": workers,
        "total_account_months": s.total_account_months,
        "total_runtime_seconds": s.total_runtime_seconds,
        "avg_time_per_account_ms": s.avg_time_per_account_ms,
        "avg_time_per_period_ms": s.avg_time_per_period_ms,
        "throughput_account_months_per_sec": s.throughput_account_months_per_sec,
        "latency_p50_ms": s.latency_p50_ms,
        "latency_p95_ms": s.latency_p95_ms,
        "latency_p99_ms": s.latency_p99_ms,
        "peak_memory_mb": s.peak_memory_mb,
        "total_proposed_trades": s.total_proposed_trades,
        "total_executed_trades": s.total_executed_trades,
        "trade_rejection_rate": round(s.trade_rejection_rate, 6),
        "compliance_breaches": s.compliance_breaches,
        "unsuitable_executed_trades": s.unsuitable_executed_trades,
        "processing_failures": s.processing_failures,
        "mean_cumulative_return": s.mean_cumulative_return,
        "mean_sharpe_ratio": s.mean_sharpe_ratio,
        "worst_max_drawdown": s.worst_max_drawdown,
    }


def main() -> int:
    env_info = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpus": os.cpu_count(),
    }

    cases = [
        run_case("baseline_seq_50x24_seed42", 50, 24, 42, 1),
        run_case("concurrent_4w_50x24_seed42", 50, 24, 42, 4),
        run_case("seed_stress_50x24_seed101", 50, 24, 101, 1),
        run_case("seed_stress_50x24_seed2026", 50, 24, 2026, 1),
        run_case("scale_10x24_seq", 10, 24, 42, 1),
        run_case("scale_25x24_seq", 25, 24, 42, 1),
        run_case("scale_100x24_seq", 100, 24, 42, 1),
    ]

    out_dir = ROOT_DIR / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"environment": env_info, "benchmarks": cases}
    (out_dir / "benchmark_results.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )

    lines = [
        "# WealthPilot AI — Empirical Benchmark Results",
        "",
        "## Environment",
        f"- Python: {env_info['python_version']}",
        f"- Platform: {env_info['platform']}",
        f"- Logical CPUs: {env_info['logical_cpus']}",
        "",
        "## Results",
        "",
        "| Case | Accounts | Months | Workers | Runtime (s) | Throughput (acct-mo/s) | p50 (ms) | p95 (ms) | p99 (ms) | Peak Mem (MB) | Rejection Rate | Breaches |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for c in cases:
        lines.append(
            f"| {c['label']} | {c['num_accounts']} | {c['horizon_months']} | {c['workers']} | "
            f"{c['total_runtime_seconds']:.3f} | {c['throughput_account_months_per_sec']:.2f} | "
            f"{c['latency_p50_ms']:.2f} | {c['latency_p95_ms']:.2f} | {c['latency_p99_ms']:.2f} | "
            f"{c['peak_memory_mb']:.2f} | {c['trade_rejection_rate']:.2%} | {c['compliance_breaches']} |"
        )
    (out_dir / "benchmark_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n".join(lines))
    breaches = sum(c["compliance_breaches"] + c["processing_failures"] for c in cases)
    return 1 if breaches > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
