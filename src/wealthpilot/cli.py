"""Typer CLI entry point for WealthPilot AI."""

from pathlib import Path

from rich.console import Console
from rich.table import Table
import typer

from wealthpilot.engine.simulator import SimulationEngine
from wealthpilot.models.config import SimulationConfig
from wealthpilot.reporting.exporter import export_simulation_artifacts

app = typer.Typer(help="WealthPilot AI: Autonomous Multi-Agent Portfolio Management System")
console = Console()


@app.command()
def simulate(
    config: Path = typer.Option(
        Path("configs/default_simulation.yaml"),
        "--config",
        "-c",
        help="Path to YAML simulation configuration.",
    ),
    seed: int | None = typer.Option(None, "--seed", "-s", help="Override random seed."),
    accounts: int | None = typer.Option(None, "--accounts", "-n", help="Override number of accounts."),
    months: int | None = typer.Option(None, "--months", "-m", help="Override horizon months."),
    output_dir: Path | None = typer.Option(None, "--output-dir", "-o", help="Output directory."),
) -> None:
    """Run end-to-end multi-agent portfolio simulation and invariant verification."""
    cfg = SimulationConfig.from_yaml(config) if config.exists() else SimulationConfig()
    if seed is not None:
        cfg.simulation.seed = seed
    if accounts is not None:
        cfg.simulation.num_accounts = accounts
    if months is not None:
        cfg.simulation.horizon_months = months
    if output_dir is not None:
        cfg.simulation.output_dir = str(output_dir)

    engine = SimulationEngine(cfg)
    result = engine.run()
    paths = export_simulation_artifacts(result, cfg.simulation.output_dir)
    s = result.summary

    table = Table(title="WealthPilot AI Simulation Summary")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")

    table.add_row("Accounts Processed", f"{s.accounts_processed}/{s.num_accounts}")
    table.add_row("Account-Months", str(s.total_account_months))
    table.add_row("Proposed / Executed Trades", f"{s.total_proposed_trades} / {s.total_executed_trades}")
    table.add_row("Rejected Trades", f"{s.total_rejected_trades} ({s.trade_rejection_rate:.2%})")
    table.add_row("Compliance Breaches", str(s.compliance_breaches))
    table.add_row("Unsuitable Executed Trades", str(s.unsuitable_executed_trades))
    table.add_row("Invariant Failures", str(s.invariant_failures))
    table.add_row("Processing Failures", str(s.processing_failures))
    table.add_row("Total Runtime (s)", f"{s.total_runtime_seconds:.3f}")
    table.add_row("Throughput (acct-mo/s)", f"{s.throughput_account_months_per_sec:.2f}")
    table.add_row("Latency p50 / p95 / p99 (ms)", f"{s.latency_p50_ms:.2f} / {s.latency_p95_ms:.2f} / {s.latency_p99_ms:.2f}")
    table.add_row("Peak Memory (MB)", f"{s.peak_memory_mb:.2f}")
    table.add_row("Mean Cumulative Return", f"{s.mean_cumulative_return:.2%}")
    table.add_row("Mean Annualized Volatility", f"{s.mean_annualized_volatility:.2%}")
    table.add_row("Mean Sharpe Ratio", f"{s.mean_sharpe_ratio:.3f}")
    table.add_row("Worst Max Drawdown", f"{s.worst_max_drawdown:.2%}")
    table.add_row("Total Transaction Costs ($)", f"{s.total_transaction_costs:,.2f}")
    console.print(table)
    console.print(f"Artifacts written to: {Path(cfg.simulation.output_dir).resolve()}")
    console.print(f"Summary JSON: {paths['summary']}")

    if s.compliance_breaches > 0 or s.invariant_failures > 0 or s.processing_failures > 0:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
