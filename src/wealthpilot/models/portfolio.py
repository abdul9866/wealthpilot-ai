"""Portfolio state, target allocation, trade proposal, and monitoring metrics."""

from pydantic import BaseModel, Field

from wealthpilot.models.enums import TradeSide


class PortfolioState(BaseModel):
    """Point-in-time holdings and performance state for one client account."""

    account_id: str
    period: int
    cash: float = Field(..., ge=0.0)
    positions: dict[str, float] = Field(default_factory=dict)
    cost_basis: dict[str, float] = Field(default_factory=dict)
    initial_capital: float = Field(..., gt=0.0)
    high_water_mark: float = Field(..., gt=0.0)
    cumulative_transaction_costs: float = Field(default=0.0, ge=0.0)
    realized_pnl: float = 0.0
    nav_history: list[float] = Field(default_factory=list)
    return_history: list[float] = Field(default_factory=list)

    def market_value(self, prices: dict[str, float]) -> float:
        """Compute total Net Asset Value (cash + mark-to-market positions)."""
        holdings_val = sum(
            qty * prices[ticker]
            for ticker, qty in self.positions.items()
            if qty > 0.0 and ticker in prices
        )
        return self.cash + holdings_val

    def weights(self, prices: dict[str, float]) -> dict[str, float]:
        """Compute current asset weights over all priced positions (cash mapped to CASH_MMF bucket separately)."""
        nav = self.market_value(prices)
        if nav <= 0.0:
            return {}
        return {
            ticker: (qty * prices[ticker]) / nav
            for ticker, qty in self.positions.items()
            if ticker in prices
        }


class TargetAllocation(BaseModel):
    """Target portfolio weights produced by PortfolioOptimizationAgent."""

    account_id: str
    period: int
    target_weights: dict[str, float]
    expected_annual_return: float
    expected_annual_volatility: float
    solver_status: str
    used_defensive_fallback: bool = False
    rebalance_triggered: bool = True
    rationale: str = ""


class TradeOrder(BaseModel):
    """Proposed single-asset trade order."""

    order_id: str = Field(..., min_length=1)
    idempotency_key: str = Field(..., min_length=1)
    account_id: str = Field(..., min_length=1)
    period: int
    ticker: str = Field(..., min_length=1)
    side: TradeSide
    quantity: float = Field(..., gt=0.0)
    reference_price: float = Field(..., gt=0.0)
    estimated_notional: float = Field(..., gt=0.0)
    estimated_cost: float = Field(..., ge=0.0)


class TradeBatchProposal(BaseModel):
    """Complete rebalance proposal for a single account at period t."""

    proposal_id: str = Field(..., min_length=1)
    account_id: str
    period: int
    target_allocation: TargetAllocation
    orders: list[TradeOrder] = Field(default_factory=list)
    proposed_by: str = "PortfolioOptimizationAgent"


class AccountSnapshotMetrics(BaseModel):
    """Post-step monitoring summary for a single account."""

    account_id: str
    period: int
    nav: float
    cash: float
    period_return: float
    cumulative_return: float
    drawdown: float
    max_drawdown: float
    realized_annual_volatility: float
    sharpe_ratio: float
    equity_weight: float
    cash_reserve_weight: float
    weighted_esg: float
    max_single_asset_weight: float
    invariant_violations: list[str] = Field(default_factory=list)
    alerts: list[str] = Field(default_factory=list)
