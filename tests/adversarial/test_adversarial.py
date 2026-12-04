"""Adversarial, boundary, and dynamic generalization tests."""

from concurrent.futures import ThreadPoolExecutor
import math

import pytest
from pydantic import ValidationError

from wealthpilot.agents import (
    ClientProfilingAgent,
    ClientProfilingInput,
    MarketAnalysisAgent,
    MarketDataError,
)
from wealthpilot.compliance import (
    AuditLedger,
    ComplianceGateAgent,
    ComplianceGateInput,
    IdempotencyLedger,
)
from wealthpilot.data import TICKERS, generate_market_series
from wealthpilot.engine import SimulationEngine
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
    SimulationConfig,
    TargetAllocation,
    TradeBatchProposal,
    TradeOrder,
    TradeSide,
    ViolationCode,
)


def _make_profile(**overrides) -> ClientProfile:
    base = {
        "account_id": "ADV-001",
        "client_name": "Adversarial Client",
        "risk_tier": RiskProfileTier.MODERATE_CONSERVATIVE,
        "initial_capital": 250_000.0,
        "horizon_years": 5,
        "max_annual_volatility": 0.085,
        "max_single_asset_weight": 0.25,
        "max_equity_weight": 0.40,
        "min_cash_reserve": 0.10,
        "max_asset_risk_tier": 4,
        "min_esg_score": 72.0,
        "max_drawdown_tolerance": 0.12,
        "rebalance_drift_threshold": 0.04,
        "excluded_asset_classes": [],
        "restricted_tickers": [],
        "risk_aversion": 5.0,
    }
    base.update(overrides)
    return ClientProfile(**base)


def test_unseen_extreme_client_profiles():
    """Verify unseen small ($1,000), ultra-high ($50M), and zero-equity profiles run with 0 breaches."""
    profiles = [
        _make_profile(
            account_id="EXT-SMALL",
            initial_capital=1_000.0,
            max_equity_weight=0.0,
            min_cash_reserve=0.50,
            max_annual_volatility=0.03,
            max_single_asset_weight=0.50,
            min_esg_score=80.0,
        ),
        _make_profile(
            account_id="EXT-WHALE",
            risk_tier=RiskProfileTier.AGGRESSIVE,
            initial_capital=50_000_000.0,
            max_equity_weight=0.90,
            min_cash_reserve=0.02,
            max_annual_volatility=0.20,
            max_single_asset_weight=0.30,
            max_asset_risk_tier=5,
            min_esg_score=0.0,
            risk_aversion=1.0,
        ),
    ]
    cfg = SimulationConfig()
    cfg.simulation.num_accounts = 2
    cfg.simulation.horizon_months = 12
    result = SimulationEngine(cfg).run(profiles=profiles)
    assert result.summary.compliance_breaches == 0
    assert result.summary.invariant_failures == 0
    assert result.summary.processing_failures == 0


def test_extreme_market_crash_40_percent():
    """Inject a -40% single-month equity crash and verify compliance & recovery."""
    cfg = SimulationConfig()
    cfg.simulation.num_accounts = 10
    cfg.simulation.horizon_months = 12
    snaps = generate_market_series(seed=42, warmup_months=12, horizon_months=12)

    # Apply -40% crash on equities at period 5 and propagate downstream periods proportionally
    equity_tickers = {"US_EQ_CORE", "US_EQ_GROWTH", "INTL_DEV_EQ", "EM_EQ"}
    shocked = [s.model_copy(deep=True) for s in snaps]
    for s in shocked:
        if s.period >= 5:
            for t in equity_tickers:
                s.prices[t] = round(s.prices[t] * 0.60, 6)
            if s.period == 5:
                s.regime = MarketRegime.STRESS

    result = SimulationEngine(cfg).run(market_snapshots=shocked)
    assert result.summary.compliance_breaches == 0
    assert result.summary.unsuitable_executed_trades == 0
    assert result.summary.processing_failures == 0


def test_missing_and_nan_market_data_blocks_trading_safely():
    snaps = generate_market_series(seed=42, warmup_months=6, horizon_months=3)
    # Missing ticker at period 1
    corrupt = [s.model_copy(deep=True) for s in snaps]
    for s in corrupt:
        if s.period == 1:
            del s.prices["US_EQ_CORE"]

    with pytest.raises(MarketDataError):
        MarketAnalysisAgent().run(
            MarketHistoryWindow(
                current_period=1,
                expected_tickers=list(TICKERS),
                snapshots=[s for s in corrupt if s.period <= 1],
            )
        )

    # NaN price at period 1
    nan_snaps = [s.model_copy(deep=True) for s in snaps]
    for s in nan_snaps:
        if s.period == 1:
            s.prices["GOLD_CMD"] = float("nan")
    with pytest.raises(MarketDataError):
        MarketAnalysisAgent().run(
            MarketHistoryWindow(
                current_period=1,
                expected_tickers=list(TICKERS),
                snapshots=[s for s in nan_snaps if s.period <= 1],
            )
        )


def test_conflicting_client_restrictions_execute_zero_buys():
    """Conflicting restrictions (too few eligible assets for max_single_asset_weight) must never trade."""
    conflicting = _make_profile(
        account_id="CONFLICT-01",
        excluded_asset_classes=[
            AssetClass.EQUITY,
            AssetClass.REAL_ASSETS,
            AssetClass.COMMODITIES,
        ],
        restricted_tickers=["US_GOVT_LONG", "IG_CORP_BOND", "HY_CORP_BOND", "TIPS_INFL", "CASH_MMF"],
        # Only US_TREAS_SHORT remains, capped at 0.20, while min_cash_reserve=0.10 requires CASH_MMF!
        max_single_asset_weight=0.20,
        min_cash_reserve=0.10,
    )
    policy = ClientProfilingAgent().run(ClientProfilingInput(profile=conflicting))
    assert not policy.is_feasible

    cfg = SimulationConfig()
    cfg.simulation.num_accounts = 1
    cfg.simulation.horizon_months = 6
    result = SimulationEngine(cfg).run(profiles=[conflicting])
    assert result.summary.total_executed_trades == 0
    assert result.final_states["CONFLICT-01"].cash == conflicting.initial_capital


def test_insufficient_cash_and_duplicate_requests():
    snaps = generate_market_series(seed=42, warmup_months=12, horizon_months=2)
    analytics = MarketAnalysisAgent().run(
        MarketHistoryWindow(
            current_period=0,
            expected_tickers=list(TICKERS),
            snapshots=[s for s in snaps if s.period <= 0],
        )
    )
    snap0 = [s for s in snaps if s.period == 0][0]
    profile = _make_profile(min_cash_reserve=0.0, max_single_asset_weight=1.0, max_equity_weight=1.0, min_esg_score=0.0, max_annual_volatility=0.30)
    state = PortfolioState(
        account_id=profile.account_id,
        period=0,
        cash=5_000.0,
        positions={},
        initial_capital=5_000.0,
        high_water_mark=5_000.0,
    )
    price_bond = analytics.current_prices["US_TREAS_SHORT"]

    idem = IdempotencyLedger()
    audit = AuditLedger()
    store = AccountStore()
    store.register_account(state)
    gate = ComplianceGateAgent(idempotency_ledger=idem, secret="adv-secret")
    executor = TradeExecutionAgent(
        account_store=store,
        idempotency_ledger=idem,
        audit_ledger=audit,
        verification_secret="adv-secret",
    )

    # 1. Insufficient funds order ($10,000 order against $5,000 cash)
    over_budget = TradeBatchProposal(
        proposal_id="P-OVER",
        account_id=profile.account_id,
        period=0,
        target_allocation=TargetAllocation(
            account_id=profile.account_id,
            period=0,
            target_weights={t: 0.0 for t in TICKERS},
            expected_annual_return=0.04,
            expected_annual_volatility=0.02,
            solver_status="ADV",
        ),
        orders=[
            TradeOrder(
                order_id="O-OVER",
                idempotency_key="K-OVER",
                account_id=profile.account_id,
                period=0,
                ticker="US_TREAS_SHORT",
                side=TradeSide.BUY,
                quantity=10_000.0 / price_bond,
                reference_price=price_bond,
                estimated_notional=10_000.0,
                estimated_cost=5.0,
            )
        ],
    )
    dec_over = gate.run(
        ComplianceGateInput(proposal=over_budget, profile=profile, portfolio=state, market=analytics)
    )
    assert not dec_over.overall_approved
    assert ViolationCode.INSUFFICIENT_CASH in dec_over.rejected_results[0].violation_codes

    # 2. Valid $2,000 order executed once, then duplicate key rejected
    valid_prop = TradeBatchProposal(
        proposal_id="P-OK",
        account_id=profile.account_id,
        period=0,
        target_allocation=over_budget.target_allocation,
        orders=[
            TradeOrder(
                order_id="O-OK",
                idempotency_key="K-DUP-1",
                account_id=profile.account_id,
                period=0,
                ticker="US_TREAS_SHORT",
                side=TradeSide.BUY,
                quantity=2_000.0 / price_bond,
                reference_price=price_bond,
                estimated_notional=2_000.0,
                estimated_cost=1.0,
            )
        ],
    )
    dec1 = gate.run(
        ComplianceGateInput(proposal=valid_prop, profile=profile, portfolio=state, market=analytics)
    )
    rep1 = executor.run(TradeExecutionInput(decision=dec1, market_snapshot=snap0, profile=profile))
    assert rep1.status == ExecutionStatus.EXECUTED

    # Submit duplicate idempotency_key
    dec2 = gate.run(
        ComplianceGateInput(
            proposal=valid_prop.model_copy(update={"proposal_id": "P-DUP"}),
            profile=profile,
            portfolio=store.get_snapshot(profile.account_id),
            market=analytics,
        )
    )
    assert not dec2.overall_approved
    assert ViolationCode.DUPLICATE_REQUEST in dec2.rejected_results[0].violation_codes


def test_concurrent_duplicate_execution_race_safety():
    """Launch 16 concurrent threads submitting the exact same signed AuthorizationDecision."""
    snaps = generate_market_series(seed=42, warmup_months=12, horizon_months=2)
    analytics = MarketAnalysisAgent().run(
        MarketHistoryWindow(
            current_period=0,
            expected_tickers=list(TICKERS),
            snapshots=[s for s in snaps if s.period <= 0],
        )
    )
    snap0 = [s for s in snaps if s.period == 0][0]
    profile = _make_profile(min_cash_reserve=0.0, max_single_asset_weight=1.0, max_equity_weight=1.0, min_esg_score=0.0, max_annual_volatility=0.30)
    state = PortfolioState(
        account_id=profile.account_id,
        period=0,
        cash=50_000.0,
        positions={},
        initial_capital=50_000.0,
        high_water_mark=50_000.0,
    )
    price = analytics.current_prices["US_TREAS_SHORT"]
    prop = TradeBatchProposal(
        proposal_id="P-RACE",
        account_id=profile.account_id,
        period=0,
        target_allocation=TargetAllocation(
            account_id=profile.account_id,
            period=0,
            target_weights={t: 0.0 for t in TICKERS},
            expected_annual_return=0.04,
            expected_annual_volatility=0.02,
            solver_status="RACE",
        ),
        orders=[
            TradeOrder(
                order_id="O-RACE",
                idempotency_key="K-RACE-UNIQUE",
                account_id=profile.account_id,
                period=0,
                ticker="US_TREAS_SHORT",
                side=TradeSide.BUY,
                quantity=10_000.0 / price,
                reference_price=price,
                estimated_notional=10_000.0,
                estimated_cost=5.0,
            )
        ],
    )
    idem = IdempotencyLedger()
    audit = AuditLedger()
    store = AccountStore()
    store.register_account(state)
    gate = ComplianceGateAgent(idempotency_ledger=idem, secret="race-secret")
    executor = TradeExecutionAgent(
        account_store=store,
        idempotency_ledger=idem,
        audit_ledger=audit,
        verification_secret="race-secret",
    )
    dec = gate.run(
        ComplianceGateInput(proposal=prop, profile=profile, portfolio=state, market=analytics)
    )

    with ThreadPoolExecutor(max_workers=8) as pool:
        reports = list(
            pool.map(
                lambda _: executor.run(
                    TradeExecutionInput(decision=dec, market_snapshot=snap0, profile=profile)
                ),
                range(16),
            )
        )

    executed = [r for r in reports if r.status == ExecutionStatus.EXECUTED]
    rejected = [r for r in reports if r.status == ExecutionStatus.REJECTED]
    assert len(executed) == 1
    assert len(rejected) == 15
    final_qty = store.get_snapshot(profile.account_id).positions["US_TREAS_SHORT"]
    assert math.isclose(final_qty, 10_000.0 / price, rel_tol=1e-6)


def test_atomic_rollback_on_mid_batch_execution_failure():
    """If the second order in a signed batch fails mid-execution, the first order must roll back."""
    snaps = generate_market_series(seed=42, warmup_months=12, horizon_months=2)
    analytics = MarketAnalysisAgent().run(
        MarketHistoryWindow(
            current_period=0,
            expected_tickers=list(TICKERS),
            snapshots=[s for s in snaps if s.period <= 0],
        )
    )
    snap0 = [s for s in snaps if s.period == 0][0]
    profile = _make_profile(min_cash_reserve=0.0, max_single_asset_weight=1.0, max_equity_weight=1.0, min_esg_score=0.0, max_annual_volatility=0.30)
    state = PortfolioState(
        account_id=profile.account_id,
        period=0,
        cash=10_000.0,
        positions={},
        initial_capital=10_000.0,
        high_water_mark=10_000.0,
    )
    p_treas = analytics.current_prices["US_TREAS_SHORT"]
    p_ig = analytics.current_prices["IG_CORP_BOND"]

    # Force a valid-looking decision at compliance time, then corrupt execution snapshot price of 2nd order
    prop = TradeBatchProposal(
        proposal_id="P-ROLLBACK",
        account_id=profile.account_id,
        period=0,
        target_allocation=TargetAllocation(
            account_id=profile.account_id,
            period=0,
            target_weights={t: 0.0 for t in TICKERS},
            expected_annual_return=0.04,
            expected_annual_volatility=0.04,
            solver_status="TEST",
        ),
        orders=[
            TradeOrder(
                order_id="O-RB-1",
                idempotency_key="K-RB-1",
                account_id=profile.account_id,
                period=0,
                ticker="US_TREAS_SHORT",
                side=TradeSide.BUY,
                quantity=2_000.0 / p_treas,
                reference_price=p_treas,
                estimated_notional=2_000.0,
                estimated_cost=1.0,
            ),
            TradeOrder(
                order_id="O-RB-2",
                idempotency_key="K-RB-2",
                account_id=profile.account_id,
                period=0,
                ticker="IG_CORP_BOND",
                side=TradeSide.BUY,
                quantity=2_000.0 / p_ig,
                reference_price=p_ig,
                estimated_notional=2_000.0,
                estimated_cost=1.0,
            ),
        ],
    )
    idem = IdempotencyLedger()
    audit = AuditLedger()
    store = AccountStore()
    store.register_account(state)
    gate = ComplianceGateAgent(idempotency_ledger=idem, secret="rb-secret")
    executor = TradeExecutionAgent(
        account_store=store,
        idempotency_ledger=idem,
        audit_ledger=audit,
        verification_secret="rb-secret",
    )
    dec = gate.run(
        ComplianceGateInput(proposal=prop, profile=profile, portfolio=state, market=analytics)
    )
    assert dec.overall_approved

    corrupt_snap = snap0.model_copy(deep=True)
    corrupt_snap.prices["IG_CORP_BOND"] = -1.0  # fail mid-batch!
    rep = executor.run(
        TradeExecutionInput(decision=dec, market_snapshot=corrupt_snap, profile=profile)
    )
    assert rep.status == ExecutionStatus.ROLLED_BACK
    after = store.get_snapshot(profile.account_id)
    assert after.cash == 10_000.0
    assert after.positions == {}


def test_invalid_simulation_configuration_rejected():
    with pytest.raises(ValidationError):
        SimulationConfig.model_validate({"simulation": {"num_accounts": 0}})
    with pytest.raises(ValidationError):
        SimulationConfig.model_validate(
            {"simulation": {"warmup_months": 4}, "market": {"lookback_window": 12}}
        )


def test_duplicate_order_id_and_cross_account_decision_rejected():
    """Duplicate order_ids in one batch and cross-account/period mismatches must be rejected."""
    snaps = generate_market_series(seed=42, warmup_months=12, horizon_months=2)
    analytics = MarketAnalysisAgent().run(
        MarketHistoryWindow(
            current_period=0,
            expected_tickers=list(TICKERS),
            snapshots=[s for s in snaps if s.period <= 0],
        )
    )
    snap0 = [s for s in snaps if s.period == 0][0]
    profile = _make_profile(
        min_cash_reserve=0.0,
        max_single_asset_weight=1.0,
        max_equity_weight=1.0,
        min_esg_score=0.0,
        max_annual_volatility=0.30,
    )
    other_profile = _make_profile(account_id="OTHER-ACC")
    state = PortfolioState(
        account_id=profile.account_id,
        period=0,
        cash=20_000.0,
        positions={},
        initial_capital=20_000.0,
        high_water_mark=20_000.0,
    )
    p_treas = analytics.current_prices["US_TREAS_SHORT"]

    dup_prop = TradeBatchProposal(
        proposal_id="P-DUP-OID",
        account_id=profile.account_id,
        period=0,
        target_allocation=TargetAllocation(
            account_id=profile.account_id,
            period=0,
            target_weights={t: 0.0 for t in TICKERS},
            expected_annual_return=0.04,
            expected_annual_volatility=0.02,
            solver_status="TEST",
        ),
        orders=[
            TradeOrder(
                order_id="SAME-OID",
                idempotency_key="K-OID-1",
                account_id=profile.account_id,
                period=0,
                ticker="US_TREAS_SHORT",
                side=TradeSide.BUY,
                quantity=2_000.0 / p_treas,
                reference_price=p_treas,
                estimated_notional=2_000.0,
                estimated_cost=1.0,
            ),
            TradeOrder(
                order_id="SAME-OID",
                idempotency_key="K-OID-2",
                account_id=profile.account_id,
                period=0,
                ticker="US_TREAS_SHORT",
                side=TradeSide.BUY,
                quantity=2_000.0 / p_treas,
                reference_price=p_treas,
                estimated_notional=2_000.0,
                estimated_cost=1.0,
            ),
        ],
    )
    idem = IdempotencyLedger()
    audit = AuditLedger()
    store = AccountStore()
    store.register_account(state)
    gate = ComplianceGateAgent(idempotency_ledger=idem, secret="audit-secret")
    executor = TradeExecutionAgent(
        account_store=store,
        idempotency_ledger=idem,
        audit_ledger=audit,
        verification_secret="audit-secret",
    )

    dec = gate.run(
        ComplianceGateInput(proposal=dup_prop, profile=profile, portfolio=state, market=analytics)
    )
    assert len(dec.all_results) == 2
    assert dec.all_results[0].status == ComplianceStatus.APPROVED
    assert dec.all_results[1].status == ComplianceStatus.REJECTED
    assert ViolationCode.DUPLICATE_REQUEST in dec.all_results[1].violation_codes

    # Cross-account decision mismatch must be rejected at execution
    cross_rep = executor.run(
        TradeExecutionInput(decision=dec, market_snapshot=snap0, profile=other_profile)
    )
    assert cross_rep.status == ExecutionStatus.REJECTED
    assert store.get_snapshot(profile.account_id).cash == 20_000.0


def test_rollback_with_missing_ticker_price_in_snapshot():
    """Missing ticker price at execution time must roll back cleanly without crashing audit logging."""
    snaps = generate_market_series(seed=42, warmup_months=12, horizon_months=2)
    analytics = MarketAnalysisAgent().run(
        MarketHistoryWindow(
            current_period=0,
            expected_tickers=list(TICKERS),
            snapshots=[s for s in snaps if s.period <= 0],
        )
    )
    snap0 = [s for s in snaps if s.period == 0][0]
    profile = _make_profile(
        min_cash_reserve=0.0,
        max_single_asset_weight=1.0,
        max_equity_weight=1.0,
        min_esg_score=0.0,
        max_annual_volatility=0.30,
    )
    state = PortfolioState(
        account_id=profile.account_id,
        period=0,
        cash=10_000.0,
        positions={},
        initial_capital=10_000.0,
        high_water_mark=10_000.0,
    )
    p_treas = analytics.current_prices["US_TREAS_SHORT"]
    prop = TradeBatchProposal(
        proposal_id="P-MISSING-PX",
        account_id=profile.account_id,
        period=0,
        target_allocation=TargetAllocation(
            account_id=profile.account_id,
            period=0,
            target_weights={t: 0.0 for t in TICKERS},
            expected_annual_return=0.04,
            expected_annual_volatility=0.02,
            solver_status="TEST",
        ),
        orders=[
            TradeOrder(
                order_id="O-MPX",
                idempotency_key="K-MPX",
                account_id=profile.account_id,
                period=0,
                ticker="US_TREAS_SHORT",
                side=TradeSide.BUY,
                quantity=2_000.0 / p_treas,
                reference_price=p_treas,
                estimated_notional=2_000.0,
                estimated_cost=1.0,
            )
        ],
    )
    idem = IdempotencyLedger()
    audit = AuditLedger()
    store = AccountStore()
    store.register_account(state)
    gate = ComplianceGateAgent(idempotency_ledger=idem, secret="mpx-secret")
    executor = TradeExecutionAgent(
        account_store=store,
        idempotency_ledger=idem,
        audit_ledger=audit,
        verification_secret="mpx-secret",
    )
    dec = gate.run(
        ComplianceGateInput(proposal=prop, profile=profile, portfolio=state, market=analytics)
    )
    missing_snap = snap0.model_copy(deep=True)
    del missing_snap.prices["US_TREAS_SHORT"]

    rep = executor.run(
        TradeExecutionInput(decision=dec, market_snapshot=missing_snap, profile=profile)
    )
    assert rep.status == ExecutionStatus.ROLLED_BACK
    assert store.get_snapshot(profile.account_id).cash == 10_000.0
    assert audit.records()[-1].reference_price == 0.0
