"""Compliance, risk assessment, execution, and audit log schemas."""

from pydantic import BaseModel, Field

from wealthpilot.models.enums import (
    ComplianceStatus,
    ExecutionStatus,
    RiskVerdict,
    TradeSide,
    ViolationCode,
)
from wealthpilot.models.portfolio import TradeOrder


class RiskAssessment(BaseModel):
    """Pre-trade and post-trade risk analysis output from RiskEvaluationAgent."""

    account_id: str
    period: int
    verdict: RiskVerdict
    pre_trade_volatility: float
    post_trade_volatility: float
    parametric_var_95: float
    expected_shortfall_95: float
    stress_test_loss_pct: float
    herfindahl_index: float
    current_drawdown: float
    reasons: list[str] = Field(default_factory=list)


class TradeComplianceResult(BaseModel):
    """Deterministic compliance evaluation result for a single proposed trade."""

    order_id: str
    idempotency_key: str
    ticker: str
    side: TradeSide
    quantity: float
    status: ComplianceStatus
    violation_codes: list[ViolationCode] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)


class AuthorizationDecision(BaseModel):
    """Cryptographically sealed compliance authorization passed to TradeExecutionAgent."""

    decision_id: str
    proposal_id: str
    account_id: str
    period: int
    approved_orders: list[TradeOrder] = Field(default_factory=list)
    rejected_results: list[TradeComplianceResult] = Field(default_factory=list)
    all_results: list[TradeComplianceResult] = Field(default_factory=list)
    overall_approved: bool
    issued_at_utc: str
    nonce: str
    signature_hmac: str


class ExecutionReport(BaseModel):
    """Atomic execution outcome produced by TradeExecutionAgent."""

    decision_id: str
    account_id: str
    period: int
    status: ExecutionStatus
    executed_order_ids: list[str] = Field(default_factory=list)
    rejected_order_ids: list[str] = Field(default_factory=list)
    total_notional_traded: float = 0.0
    total_transaction_cost: float = 0.0
    ending_cash: float
    ending_nav: float
    failure_reason: str | None = None


class AuditRecord(BaseModel):
    """Immutable audit log entry capturing proposal, authorization, and execution."""

    record_id: str
    timestamp_utc: str
    account_id: str
    period: int
    proposal_id: str
    decision_id: str
    order_id: str
    idempotency_key: str
    ticker: str
    side: TradeSide
    quantity: float
    reference_price: float
    estimated_notional: float
    compliance_status: ComplianceStatus
    violation_codes: list[ViolationCode] = Field(default_factory=list)
    compliance_reasons: list[str] = Field(default_factory=list)
    execution_status: ExecutionStatus
    transaction_cost: float = 0.0


class SimulationSummary(BaseModel):
    """Aggregate benchmark and invariant summary for a complete simulation run."""

    seed: int
    num_accounts: int
    horizon_months: int
    accounts_processed: int
    total_account_months: int
    total_proposed_trades: int
    total_approved_trades: int
    total_rejected_trades: int
    total_executed_trades: int
    trade_rejection_rate: float
    compliance_breaches: int
    unsuitable_executed_trades: int
    invariant_failures: int
    processing_failures: int
    total_runtime_seconds: float
    avg_time_per_account_ms: float
    avg_time_per_period_ms: float
    throughput_account_months_per_sec: float
    latency_p50_ms: float
    latency_p95_ms: float
    latency_p99_ms: float
    peak_memory_mb: float
    mean_cumulative_return: float
    mean_annualized_volatility: float
    mean_sharpe_ratio: float
    worst_max_drawdown: float
    total_transaction_costs: float
