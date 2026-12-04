"""Client mandate and suitability policy schemas."""

from pydantic import BaseModel, Field

from wealthpilot.models.enums import AssetClass, RiskProfileTier


class ClientProfile(BaseModel):
    """Authoritative investment mandate and constraints for a single client account."""

    account_id: str = Field(..., min_length=1)
    client_name: str = Field(..., min_length=1)
    risk_tier: RiskProfileTier
    initial_capital: float = Field(..., gt=0.0)
    horizon_years: int = Field(..., ge=1, le=50)
    max_annual_volatility: float = Field(..., gt=0.0, le=1.0)
    max_single_asset_weight: float = Field(..., gt=0.0, le=1.0)
    max_equity_weight: float = Field(..., ge=0.0, le=1.0)
    min_cash_reserve: float = Field(..., ge=0.0, le=1.0)
    max_asset_risk_tier: int = Field(..., ge=1, le=5)
    min_esg_score: float = Field(default=0.0, ge=0.0, le=100.0)
    max_drawdown_tolerance: float = Field(..., gt=0.0, le=1.0)
    rebalance_drift_threshold: float = Field(default=0.04, gt=0.0, le=0.5)
    excluded_asset_classes: list[AssetClass] = Field(default_factory=list)
    restricted_tickers: list[str] = Field(default_factory=list)
    risk_aversion: float = Field(..., gt=0.0, le=50.0)


class ClientSuitabilityPolicy(BaseModel):
    """Derived feasibility and eligibility constraints computed by ClientProfilingAgent."""

    account_id: str
    is_feasible: bool
    infeasibility_reasons: list[str] = Field(default_factory=list)
    eligible_tickers: list[str] = Field(default_factory=list)
    ineligible_reasons: dict[str, str] = Field(default_factory=dict)
    upper_bounds: dict[str, float] = Field(default_factory=dict)
    lower_bounds: dict[str, float] = Field(default_factory=dict)
    effective_max_volatility: float
    effective_max_equity_weight: float
    effective_min_cash_reserve: float
    effective_min_esg_score: float
    effective_risk_aversion: float
