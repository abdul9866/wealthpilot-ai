"""Integration tests for full multi-agent 50-account, 24-month simulations."""

from pathlib import Path

from wealthpilot.engine import SimulationEngine
from wealthpilot.models import SimulationConfig
from wealthpilot.reporting import export_simulation_artifacts


def test_full_50_account_24_month_simulation():
    cfg = SimulationConfig()
    cfg.simulation.num_accounts = 50
    cfg.simulation.horizon_months = 24
    cfg.simulation.seed = 42
    cfg.simulation.concurrency_workers = 4

    result = SimulationEngine(cfg).run()
    s = result.summary

    assert s.accounts_processed == 50
    assert s.total_account_months == 1200
    assert s.compliance_breaches == 0
    assert s.unsuitable_executed_trades == 0
    assert s.invariant_failures == 0
    assert s.processing_failures == 0
    assert s.total_executed_trades > 0
    assert s.total_runtime_seconds < 180.0


def test_simulation_reproducibility_same_seed():
    cfg1 = SimulationConfig()
    cfg1.simulation.num_accounts = 15
    cfg1.simulation.horizon_months = 12
    cfg1.simulation.seed = 99
    cfg1.simulation.concurrency_workers = 1

    cfg2 = cfg1.model_copy(deep=True)
    cfg2.simulation.concurrency_workers = 4

    r1 = SimulationEngine(cfg1).run()
    r2 = SimulationEngine(cfg2).run()

    assert r1.summary.total_executed_trades == r2.summary.total_executed_trades
    assert r1.summary.mean_cumulative_return == r2.summary.mean_cumulative_return
    for acc_id in r1.final_states:
        assert r1.final_states[acc_id].cash == r2.final_states[acc_id].cash
        assert r1.final_states[acc_id].positions == r2.final_states[acc_id].positions


def test_artifact_export(tmp_path: Path):
    cfg = SimulationConfig()
    cfg.simulation.num_accounts = 5
    cfg.simulation.horizon_months = 6
    result = SimulationEngine(cfg).run()
    paths = export_simulation_artifacts(result, tmp_path)
    for p in paths.values():
        assert p.exists()
        assert p.stat().st_size > 0
