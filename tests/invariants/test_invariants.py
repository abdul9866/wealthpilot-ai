"""Automated verification of all 12 mandatory system invariants."""

import math

import pytest

from wealthpilot.data import ASSET_BY_TICKER, CASH_TICKER
from wealthpilot.engine import SimulationEngine
from wealthpilot.models import (
    ComplianceStatus,
    ExecutionStatus,
    SimulationConfig,
    TradeSide,
)


@pytest.mark.parametrize("seed", [42, 777])
def test_all_system_invariants_across_seeds(seed: int):
    cfg = SimulationConfig()
    cfg.simulation.num_accounts = 50
    cfg.simulation.horizon_months = 24
    cfg.simulation.seed = seed
    cfg.simulation.concurrency_workers = 4

    result = SimulationEngine(cfg).run()
    s = result.summary

    # Invariant 7: All 50 accounts processed across all 24 months
    assert s.accounts_processed == 50
    assert s.total_account_months == 1200
    assert s.processing_failures == 0

    # Invariant 12: Zero compliance breaches
    assert s.compliance_breaches == 0
    assert s.unsuitable_executed_trades == 0
    assert s.invariant_failures == 0

    # Invariant 1, 5, 10: Every executed trade was approved and suitable with audit record
    profile_map = {p.account_id: p for p in result.profiles}
    seen_idem_keys: set[str] = set()
    for rec in result.audit_records:
        assert rec.record_id and rec.proposal_id and rec.decision_id
        if rec.execution_status == ExecutionStatus.EXECUTED:
            assert rec.compliance_status == ComplianceStatus.APPROVED
            assert rec.violation_codes == []
            # Invariant 4: No duplicate idempotency key executed twice
            assert rec.idempotency_key not in seen_idem_keys
            seen_idem_keys.add(rec.idempotency_key)

            prof = profile_map[rec.account_id]
            asset = ASSET_BY_TICKER[rec.ticker]
            if rec.side == TradeSide.BUY:
                assert rec.ticker not in prof.restricted_tickers
                assert asset.asset_class not in prof.excluded_asset_classes
                assert asset.risk_tier <= prof.max_asset_risk_tier

    # Invariant 2, 6, 11: Every account-month post-trade snapshot satisfies mathematical & mandate limits
    for metric in result.account_metrics:
        assert metric.invariant_violations == []
        assert metric.cash >= -1e-6
        assert math.isfinite(metric.nav) and metric.nav > 0.0

    # Invariant 3: Account isolation & non-negative state
    for acc_id, state in result.final_states.items():
        assert state.account_id == acc_id
        assert state.cash >= 0.0
        for qty in state.positions.values():
            assert qty >= 0.0 and math.isfinite(qty)
