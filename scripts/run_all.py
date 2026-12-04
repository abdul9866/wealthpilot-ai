"""One-command end-to-end execution script for WealthPilot AI."""

import argparse
from pathlib import Path
import sys

# Allow direct execution without editable install when PYTHONPATH is unset
ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from wealthpilot.engine.simulator import SimulationEngine
from wealthpilot.models.config import SimulationConfig
from wealthpilot.reporting.exporter import export_simulation_artifacts


def main() -> int:
    parser = argparse.ArgumentParser(description="Run WealthPilot AI 50-account, 24-month simulation.")
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT_DIR / "configs" / "default_simulation.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Optional random seed override.")
    args = parser.parse_args()

    cfg = SimulationConfig.from_yaml(args.config) if args.config.exists() else SimulationConfig()
    if args.seed is not None:
        cfg.simulation.seed = args.seed

    result = SimulationEngine(cfg).run()
    out_dir = ROOT_DIR / cfg.simulation.output_dir
    paths = export_simulation_artifacts(result, out_dir)
    s = result.summary

    print("=== WealthPilot AI End-to-End Simulation ===")
    print(f"Accounts processed       : {s.accounts_processed}/{s.num_accounts}")
    print(f"Total account-months     : {s.total_account_months}")
    print(f"Proposed / Executed      : {s.total_proposed_trades} / {s.total_executed_trades}")
    print(f"Compliance breaches      : {s.compliance_breaches}")
    print(f"Unsuitable trades        : {s.unsuitable_executed_trades}")
    print(f"Invariant failures       : {s.invariant_failures}")
    print(f"Processing failures      : {s.processing_failures}")
    print(f"Runtime (s)              : {s.total_runtime_seconds:.3f}")
    print(f"Throughput (acct-mo/s)   : {s.throughput_account_months_per_sec:.2f}")
    print(f"Latency p50/p95/p99 (ms) : {s.latency_p50_ms:.2f} / {s.latency_p95_ms:.2f} / {s.latency_p99_ms:.2f}")
    print(f"Peak memory (MB)         : {s.peak_memory_mb:.2f}")
    print(f"Mean cumulative return   : {s.mean_cumulative_return:.2%}")
    print(f"Mean annualized vol      : {s.mean_annualized_volatility:.2%}")
    print(f"Mean Sharpe ratio        : {s.mean_sharpe_ratio:.3f}")
    print(f"Worst max drawdown       : {s.worst_max_drawdown:.2%}")
    print(f"Total tx costs ($)       : {s.total_transaction_costs:,.2f}")
    print(f"Summary artifact         : {paths['summary']}")

    if s.compliance_breaches > 0 or s.invariant_failures > 0 or s.processing_failures > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
