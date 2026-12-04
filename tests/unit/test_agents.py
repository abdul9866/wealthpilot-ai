"""Unit tests for all 7 WealthPilot AI agents."""

import math

import numpy as np
import pytest

from wealthpilot.agents import (
    ClientProfilingAgent,
    ClientProfilingInput,
    MarketAnalysisAgent,
    MarketDataError,
    PortfolioMonitoringAgent,
    PortfolioMonitoringInput,
    PortfolioOptimizationAgent,
    PortfolioOptimizationInput,
    RiskEvaluationAgent,
    RiskEvaluationInput,
)
from wealthpilot.compliance import (
    AuditLedger,
    ComplianceGateAgent,
    ComplianceGateInput,
    IdempotencyLedger,
)
from wealthpilot.data import TICKERS, generate_market_series
from wealthpilot.execution import AccountStore, TradeExecutionAgent, TradeExecutionInput
from wealthpilot.models import (
    AssetClass,
    ClientProfile,
    ComplianceStatus,
    ExecutionStatus,
    MarketHistoryWindow,
    MarketRegime,
    MarketSnapshot,
    PortfolioState,
    RiskProfileTier,
    RiskVerdict,
    TradeBatchProposal,
    TradeOrder,
    TradeSide,
    ViolationCode,
)


def _sample_profile(**overrides) -> ClientProfile:
    base = {
        "account_id": "ACC-TEST",
        "client_name": "Test Client",
        "risk_tier": RiskProfileTier.BALANCED,
        "initial_capital": 100_000.0,
        "horizon_years": 10,
        "max_annual_volatility": 0.11,
        "max_single_asset_weight": 0.25,
        "max_equity_weight": 0.60,
        "min_cash_reserve": 0.05,
        "max_asset_risk_tier": 4,
        "min_esg_score": 70.0,
        "max_drawdown_tolerance": 0.18,
        "rebalance_drift_threshold": 0.04,
        "excluded_asset_classes": [AssetClass.COMMODITIES],
        "restricted_tickers": ["HY_CORP_BOND"],
        "risk_aversion": 3.5,
    }
    base.update(overrides)
    return ClientProfile(**base)


def _sample_analytics(seed: int = 42):
    snaps = generate_market_series(seed=seed, warmup_months=12, horizon_months=2)
    window = MarketHistoryWindow(
        current_period=0,
        expected_tickers=list(TICKERS),
        snapshots=[s for s in snaps if s.period <= 0],
    )
    return snaps, MarketAnalysisAgent().run(window)


def test_market_analysis_valid_and_spd():
    _, analytics = _sample_analytics()
    cov = np.array(analytics.covariance_matrix)
    assert cov.shape == (len(TICKERS), len(TICKERS))
    eigvals = np.linalg.eigvalsh(cov)
    assert np.all(eigvals > 0.0)


def test_market_analysis_rejects_corrupt_price():
    snaps = generate_market_series(seed=42, warmup_months=6, horizon_months=2)
    bad_snaps = [s.model_copy(deep=True) for s in snaps if s.period <= 0]
    bad_snaps[-1].prices["US_EQ_CORE"] = -5.0
    window = MarketHistoryWindow(
        current_period=0, expected_tickers=list(TICKERS), snapshots=bad_snaps
    )
    with pytest.raises(MarketDataError):
        MarketAnalysisAgent().run(window)


def test_client_profiling_detects_infeasible_mandate():
    bad_profile = _sample_profile(
        restricted_tickers=["CASH_MMF"],
        min_cash_reserve=0.10,
    )
    policy = ClientProfilingAgent().run(ClientProfilingInput(profile=bad_profile))
    assert not policy.is_feasible
    assert any("CASH_MMF" in r for r in policy.infeasibility_reasons)


def test_client_profiling_detects_impossible_esg():
    bad_profile = _sample_profile(min_esg_score=95.0)
    policy = ClientProfilingAgent().run(ClientProfilingInput(profile=bad_profile))
    assert not policy.is_feasible
    assert any("ESG" in r for r in policy.infeasibility_reasons)


def test_optimizer_and_compliance_end_to_end():
    snaps, analytics = _sample_analytics()
    profile = _sample_profile()
    policy = ClientProfilingAgent().run(ClientProfilingInput(profile=profile))
    assert policy.is_feasible

    state = PortfolioState(
        account_id=profile.account_id,
        period=0,
        cash=profile.initial_capital,
        positions={},
        initial_capital=profile.initial_capital,
        high_water_mark=profile.initial_capital,
    )

    proposal = PortfolioOptimizationAgent().run(
        PortfolioOptimizationInput(
            profile=profile, policy=policy, market=analytics, portfolio=state
        )
    )
    assert proposal.target_allocation.rebalance_triggered
    assert len(proposal.orders) > 0
    assert math.isclose(
        sum(proposal.target_allocation.target_weights.values()), 1.0, abs_tol=1e-4
    )

    risk = RiskEvaluationAgent().run(
        RiskEvaluationInput(
            profile=profile, market=analytics, portfolio=state, proposal=proposal
        )
    )
    assert risk.verdict == RiskVerdict.APPROVE

    idem = IdempotencyLedger()
    audit = AuditLedger()
    store = AccountStore()
    store.register_account(state)

    gate = ComplianceGateAgent(idempotency_ledger=idem, secret="test-secret-123")
    decision = gate.run(
        ComplianceGateInput(
            proposal=proposal, profile=profile, portfolio=state, market=analytics
        )
    )
    assert decision.overall_approved
    assert len(decision.approved_orders) == len(proposal.orders)

    executor = TradeExecutionAgent(
        account_store=store,
        idempotency_ledger=idem,
        audit_ledger=audit,
        verification_secret="test-secret-123",
    )
    snap0 = [s for s in snaps if s.period == 0][0]
    report = executor.run(
        TradeExecutionInput(decision=decision, market_snapshot=snap0, profile=profile)
    )
    assert report.status == ExecutionStatus.EXECUTED

    monitor = PortfolioMonitoringAgent(account_store=store)
    metrics = monitor.run(
        PortfolioMonitoringInput(
            account_id=profile.account_id, profile=profile, market=analytics
        )
    )
    assert metrics.invariant_violations == []


def test_execution_rejects_tampered_hmac_and_preserves_state():
    snaps, analytics = _sample_analytics()
    profile = _sample_profile()
    policy = ClientProfilingAgent().run(ClientProfilingInput(profile=profile))
    state = PortfolioState(
        account_id=profile.account_id,
        period=0,
        cash=profile.initial_capital,
        positions={},
        initial_capital=profile.initial_capital,
        high_water_mark=profile.initial_capital,
    )
    proposal = PortfolioOptimizationAgent().run(
        PortfolioOptimizationInput(
            profile=profile, policy=policy, market=analytics, portfolio=state
        )
    )

    idem = IdempotencyLedger()
    audit = AuditLedger()
    store = AccountStore()
    store.register_account(state)

    gate = ComplianceGateAgent(idempotency_ledger=idem, secret="real-secret-123")
    decision = gate.run(
        ComplianceGateInput(
            proposal=proposal, profile=profile, portfolio=state, market=analytics
        )
    )
    # Tamper with signature
    tampered = decision.model_copy(update={"signature_hmac": "0" * 64})
    executor = TradeExecutionAgent(
        account_store=store,
        idempotency_ledger=idem,
        audit_ledger=audit,
        verification_secret="real-secret-123",
    )
    snap0 = [s for s in snaps if s.period == 0][0]
    report = executor.run(
        TradeExecutionInput(decision=tampered, market_snapshot=snap0, profile=profile)
    )
    assert report.status == ExecutionStatus.REJECTED
    assert "INVALID_AUTHORIZATION" in (report.failure_reason or "")
    after_state = store.get_snapshot(profile.account_id)
    assert after_state.cash == profile.initial_capital
    assert after_state.positions == {}


def test_compliance_gate_prunes_restricted_and_overconcentrated_orders():
    _, analytics = _sample_analytics()
    profile = _sample_profile()
    state = PortfolioState(
        account_id=profile.account_id,
        period=0,
        cash=100_000.0,
        positions={},
        initial_capital=100_000.0,
        high_water_mark=100_000.0,
    )
    price_hy = analytics.current_prices["HY_CORP_BOND"]
    price_core = analytics.current_prices["US_EQ_CORE"]
    price_treas = analytics.current_prices["US_TREAS_SHORT"]

    bad_orders = [
        TradeOrder(
            order_id="O1",
            idempotency_key="K1",
            account_id=profile.account_id,
            period=0,
            ticker="HY_CORP_BOND",  # restricted
            side=TradeSide.BUY,
            quantity=100.0,
            reference_price=price_hy,
            estimated_notional=100.0 * price_hy,
            estimated_cost=5.0,
        ),
        TradeOrder(
            order_id="O2",
            idempotency_key="K2",
            account_id=profile.account_id,
            period=0,
            ticker="US_EQ_CORE",  # > 25% concentration
            side=TradeSide.BUY,
            quantity=40_000.0 / price_core,
            reference_price=price_core,
            estimated_notional=40_000.0,
            estimated_cost=20.0,
        ),
        TradeOrder(
            order_id="O3",
            idempotency_key="K3",
            account_id=profile.account_id,
            period=0,
            ticker="US_TREAS_SHORT",  # valid
            side=TradeSide.BUY,
            quantity=10_000.0 / price_treas,
            reference_price=price_treas,
            estimated_notional=10_000.0,
            estimated_cost=5.0,
        ),
    ]
    from wealthpilot.models import TargetAllocation

    proposal = TradeBatchProposal(
        proposal_id="P-BAD",
        account_id=profile.account_id,
        period=0,
        target_allocation=TargetAllocation(
            account_id=profile.account_id,
            period=0,
            target_weights={t: 0.0 for t in TICKERS},
            expected_annual_return=0.05,
            expected_annual_volatility=0.05,
            solver_status="TEST",
        ),
        orders=bad_orders,
    )
    gate = ComplianceGateAgent(idempotency_ledger=IdempotencyLedger(), secret="sec")
    decision = gate.run(
        ComplianceGateInput(
            proposal=proposal, profile=profile, portfolio=state, market=analytics
        )
    )
    assert not decision.overall_approved
    assert [o.order_id for o in decision.approved_orders] == ["O3"]
    res_map = {r.order_id: r for r in decision.all_results}
    assert ViolationCode.ASSET_RESTRICTED in res_map["O1"].violation_codes
    assert ViolationCode.CONCENTRATION_BREACH in res_map["O2"].violation_codes
    assert res_map["O3"].status == ComplianceStatus.APPROVED
