"""SimulationEngine: coordinates the 7-agent portfolio management lifecycle."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
import time

logger = logging.getLogger(__name__)

import numpy as np
import psutil

from wealthpilot.agents.base import MarketDataError
from wealthpilot.agents.client_profiling import ClientProfilingAgent, ClientProfilingInput
from wealthpilot.agents.market_analysis import MarketAnalysisAgent
from wealthpilot.agents.monitoring import PortfolioMonitoringAgent, PortfolioMonitoringInput
from wealthpilot.agents.portfolio_optimization import (
    PortfolioOptimizationAgent,
    PortfolioOptimizationInput,
)
from wealthpilot.agents.risk_evaluation import RiskEvaluationAgent, RiskEvaluationInput
from wealthpilot.compliance.gate import ComplianceGateAgent, ComplianceGateInput
from wealthpilot.compliance.ledger import AuditLedger, IdempotencyLedger
from wealthpilot.data.client_generator import generate_client_profiles
from wealthpilot.data.market_simulator import generate_market_series
from wealthpilot.data.universe import ASSET_BY_TICKER, TICKERS
from wealthpilot.execution.executor import AccountStore, TradeExecutionAgent, TradeExecutionInput
from wealthpilot.models.client import ClientProfile
from wealthpilot.models.compliance import AuditRecord, ExecutionReport, SimulationSummary
from wealthpilot.models.config import SimulationConfig
from wealthpilot.models.enums import (
    ComplianceStatus,
    ExecutionStatus,
    RiskVerdict,
    TradeSide,
)
from wealthpilot.models.market import MarketAnalytics, MarketHistoryWindow, MarketSnapshot
from wealthpilot.models.portfolio import AccountSnapshotMetrics, PortfolioState


class SimulationResult:
    """Complete artifacts returned by SimulationEngine.run()."""

    def __init__(
        self,
        summary: SimulationSummary,
        profiles: list[ClientProfile],
        market_snapshots: list[MarketSnapshot],
        account_metrics: list[AccountSnapshotMetrics],
        execution_reports: list[ExecutionReport],
        audit_records: list[AuditRecord],
        final_states: dict[str, PortfolioState],
    ) -> None:
        self.summary = summary
        self.profiles = profiles
        self.market_snapshots = market_snapshots
        self.account_metrics = account_metrics
        self.execution_reports = execution_reports
        self.audit_records = audit_records
        self.final_states = final_states


class SimulationEngine:
    """Orchestrates multi-agent asset management across N accounts and T periods."""

    def __init__(self, config: SimulationConfig | None = None) -> None:
        self.config = config or SimulationConfig()

    def run(
        self,
        profiles: list[ClientProfile] | None = None,
        market_snapshots: list[MarketSnapshot] | None = None,
    ) -> SimulationResult:
        cfg = self.config
        proc = psutil.Process()
        peak_rss_bytes = proc.memory_info().rss
        t_start = time.perf_counter()

        profiles_list = (
            profiles
            if profiles is not None
            else generate_client_profiles(
                num_accounts=cfg.simulation.num_accounts,
                seed=cfg.simulation.seed,
            )
        )
        snapshots = (
            market_snapshots
            if market_snapshots is not None
            else generate_market_series(
                seed=cfg.simulation.seed,
                warmup_months=cfg.simulation.warmup_months,
                horizon_months=cfg.simulation.horizon_months,
            )
        )

        # Initialize isolated account store and shared thread-safe ledgers
        store = AccountStore()
        for p in profiles_list:
            store.register_account(
                PortfolioState(
                    account_id=p.account_id,
                    period=0,
                    cash=p.initial_capital,
                    positions={},
                    cost_basis={},
                    initial_capital=p.initial_capital,
                    high_water_mark=p.initial_capital,
                )
            )

        idempotency_ledger = IdempotencyLedger()
        audit_ledger = AuditLedger()

        market_agent = MarketAnalysisAgent(
            lookback_window=cfg.market.lookback_window,
            shrinkage_return_weight=cfg.market.shrinkage_return_weight,
            shrinkage_cov_alpha=cfg.market.shrinkage_cov_alpha,
        )
        profiling_agent = ClientProfilingAgent()
        opt_agent = PortfolioOptimizationAgent()
        risk_agent = RiskEvaluationAgent()
        compliance_agent = ComplianceGateAgent(
            idempotency_ledger=idempotency_ledger,
            secret=cfg.compliance.default_secret,
            secret_env_var=cfg.compliance.hmac_secret_env,
            weight_tolerance=cfg.compliance.weight_tolerance,
        )
        execution_agent = TradeExecutionAgent(
            account_store=store,
            idempotency_ledger=idempotency_ledger,
            audit_ledger=audit_ledger,
            verification_secret=compliance_agent.verification_secret,
        )
        monitoring_agent = PortfolioMonitoringAgent(account_store=store)

        # Precompute client suitability policies
        policies = {
            p.account_id: profiling_agent.run(ClientProfilingInput(profile=p))
            for p in profiles_list
        }
        profile_by_id = {p.account_id: p for p in profiles_list}

        snap_by_period = {s.period: s for s in snapshots}
        active_periods = [
            p for p in sorted(snap_by_period.keys()) if 0 <= p < cfg.simulation.horizon_months
        ]

        all_metrics: list[AccountSnapshotMetrics] = []
        all_reports: list[ExecutionReport] = []
        account_month_latencies_ms: list[float] = []
        period_durations_ms: list[float] = []
        processing_failures = 0

        def process_account_period(
            profile: ClientProfile,
            analytics: MarketAnalytics,
            snap: MarketSnapshot,
        ) -> tuple[ExecutionReport, AccountSnapshotMetrics, float]:
            t0 = time.perf_counter()
            policy = policies[profile.account_id]
            state = store.get_snapshot(profile.account_id)

            proposal = opt_agent.run(
                PortfolioOptimizationInput(
                    profile=profile,
                    policy=policy,
                    market=analytics,
                    portfolio=state,
                    min_trade_notional=cfg.simulation.min_trade_notional,
                    turnover_penalty=cfg.optimization.turnover_penalty,
                    volatility_safety_margin=cfg.optimization.volatility_safety_margin,
                    max_solver_iterations=cfg.optimization.max_solver_iterations,
                    attempt_id=0,
                )
            )

            risk = risk_agent.run(
                RiskEvaluationInput(
                    profile=profile,
                    market=analytics,
                    portfolio=state,
                    proposal=proposal,
                )
            )

            if risk.verdict in (RiskVerdict.VETO, RiskVerdict.SCALE_DOWN) and proposal.orders:
                # Re-optimize with tighter equity cap to de-risk while keeping suitability
                tightened_cap = max(0.0, min(profile.max_equity_weight * 0.5, 0.25))
                proposal = opt_agent.run(
                    PortfolioOptimizationInput(
                        profile=profile,
                        policy=policy,
                        market=analytics,
                        portfolio=state,
                        min_trade_notional=cfg.simulation.min_trade_notional,
                        turnover_penalty=cfg.optimization.turnover_penalty,
                        volatility_safety_margin=cfg.optimization.volatility_safety_margin,
                        max_solver_iterations=cfg.optimization.max_solver_iterations,
                        equity_cap_override=tightened_cap,
                        attempt_id=1,
                    )
                )

            decision = compliance_agent.run(
                ComplianceGateInput(
                    proposal=proposal,
                    profile=profile,
                    portfolio=state,
                    market=analytics,
                )
            )

            exec_report = execution_agent.run(
                TradeExecutionInput(
                    decision=decision,
                    market_snapshot=snap,
                    profile=profile,
                )
            )

            metrics = monitoring_agent.run(
                PortfolioMonitoringInput(
                    account_id=profile.account_id,
                    profile=profile,
                    market=analytics,
                    weight_tolerance=cfg.compliance.weight_tolerance,
                )
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return exec_report, metrics, elapsed_ms

        pool: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=cfg.simulation.concurrency_workers)
            if cfg.simulation.concurrency_workers > 1
            else None
        )
        try:
            for period in active_periods:
                p_start = time.perf_counter()
                window_snaps = [s for s in snapshots if s.period <= period]
                try:
                    analytics = market_agent.run(
                        MarketHistoryWindow(
                            current_period=period,
                            expected_tickers=list(TICKERS),
                            snapshots=window_snaps,
                        )
                    )
                except MarketDataError:
                    processing_failures += len(profiles_list)
                    period_durations_ms.append((time.perf_counter() - p_start) * 1000.0)
                    continue

                snap = snap_by_period[period]

                if pool is None:
                    for profile in profiles_list:
                        try:
                            rep, met, lat = process_account_period(profile, analytics, snap)
                            all_reports.append(rep)
                            all_metrics.append(met)
                            account_month_latencies_ms.append(lat)
                        except Exception as exc:
                            logger.exception("Account %s failed at period %s: %s", profile.account_id, period, exc)
                            processing_failures += 1
                else:
                    period_results: list[tuple[ExecutionReport, AccountSnapshotMetrics, float]] = []
                    futures = [
                        pool.submit(process_account_period, profile, analytics, snap)
                        for profile in profiles_list
                    ]
                    for fut in as_completed(futures):
                        try:
                            period_results.append(fut.result())
                        except Exception as exc:
                            logger.exception("Concurrent account processing failed at period %s: %s", period, exc)
                            processing_failures += 1
                    period_results.sort(key=lambda item: item[0].account_id)
                    for rep, met, lat in period_results:
                        all_reports.append(rep)
                        all_metrics.append(met)
                        account_month_latencies_ms.append(lat)

                period_durations_ms.append((time.perf_counter() - p_start) * 1000.0)
                peak_rss_bytes = max(peak_rss_bytes, proc.memory_info().rss)
        finally:
            if pool is not None:
                pool.shutdown(wait=True)

        total_runtime_s = time.perf_counter() - t_start
        peak_rss_bytes = max(peak_rss_bytes, proc.memory_info().rss)
        peak_mem_mb = peak_rss_bytes / (1024.0 * 1024.0)

        audit_records = audit_ledger.records()
        final_states = {p.account_id: store.get_snapshot(p.account_id) for p in profiles_list}

        # Independent post-run audit verification
        total_proposed = len(audit_records)
        total_approved = sum(
            1 for r in audit_records if r.compliance_status == ComplianceStatus.APPROVED
        )
        total_rejected = sum(
            1 for r in audit_records if r.compliance_status == ComplianceStatus.REJECTED
        )
        total_executed = sum(
            1 for r in audit_records if r.execution_status == ExecutionStatus.EXECUTED
        )

        unsuitable_executed = 0
        for rec in audit_records:
            if rec.execution_status == ExecutionStatus.EXECUTED:
                prof = profile_by_id[rec.account_id]
                asset = ASSET_BY_TICKER.get(rec.ticker)
                if rec.side == TradeSide.BUY:
                    if (
                        asset is None
                        or rec.ticker in prof.restricted_tickers
                        or asset.asset_class in prof.excluded_asset_classes
                        or asset.risk_tier > prof.max_asset_risk_tier
                    ):
                        unsuitable_executed += 1

        invariant_failures = sum(len(m.invariant_violations) for m in all_metrics)
        compliance_breaches = invariant_failures + unsuitable_executed

        lat_arr = np.array(account_month_latencies_ms or [0.0], dtype=np.float64)
        p50, p95, p99 = np.percentile(lat_arr, [50.0, 95.0, 99.0])

        final_period = active_periods[-1] if active_periods else 0
        final_metrics = [m for m in all_metrics if m.period == final_period]

        mean_cum_ret = (
            float(np.mean([m.cumulative_return for m in final_metrics])) if final_metrics else 0.0
        )
        mean_ann_vol = (
            float(np.mean([m.realized_annual_volatility for m in final_metrics]))
            if final_metrics
            else 0.0
        )
        mean_sharpe = (
            float(np.mean([m.sharpe_ratio for m in final_metrics])) if final_metrics else 0.0
        )
        worst_mdd = (
            float(max((m.max_drawdown for m in final_metrics), default=0.0))
        )
        total_tx_costs = float(sum(s.cumulative_transaction_costs for s in final_states.values()))

        total_account_months = len(all_metrics)
        num_accounts = len(profiles_list)
        num_periods = len(active_periods)

        summary = SimulationSummary(
            seed=cfg.simulation.seed,
            num_accounts=num_accounts,
            horizon_months=cfg.simulation.horizon_months,
            accounts_processed=len({m.account_id for m in all_metrics}),
            total_account_months=total_account_months,
            total_proposed_trades=total_proposed,
            total_approved_trades=total_approved,
            total_rejected_trades=total_rejected,
            total_executed_trades=total_executed,
            trade_rejection_rate=(total_rejected / total_proposed) if total_proposed > 0 else 0.0,
            compliance_breaches=compliance_breaches,
            unsuitable_executed_trades=unsuitable_executed,
            invariant_failures=invariant_failures,
            processing_failures=processing_failures,
            total_runtime_seconds=round(total_runtime_s, 4),
            avg_time_per_account_ms=round(
                (total_runtime_s * 1000.0) / num_accounts if num_accounts else 0.0, 3
            ),
            avg_time_per_period_ms=round(
                float(np.mean(period_durations_ms)) if period_durations_ms else 0.0, 3
            ),
            throughput_account_months_per_sec=round(
                total_account_months / total_runtime_s if total_runtime_s > 0 else 0.0, 2
            ),
            latency_p50_ms=round(float(p50), 3),
            latency_p95_ms=round(float(p95), 3),
            latency_p99_ms=round(float(p99), 3),
            peak_memory_mb=round(peak_mem_mb, 2),
            mean_cumulative_return=round(mean_cum_ret, 6),
            mean_annualized_volatility=round(mean_ann_vol, 6),
            mean_sharpe_ratio=round(mean_sharpe, 4),
            worst_max_drawdown=round(worst_mdd, 6),
            total_transaction_costs=round(total_tx_costs, 2),
        )

        return SimulationResult(
            summary=summary,
            profiles=profiles_list,
            market_snapshots=snapshots,
            account_metrics=all_metrics,
            execution_reports=all_reports,
            audit_records=audit_records,
            final_states=final_states,
        )
