"""Market data and analytics schemas."""

from pydantic import BaseModel, Field

from wealthpilot.models.enums import MarketRegime


class MarketSnapshot(BaseModel):
    """Single-period cross-sectional market prices and regime label."""

    period: int
    regime: MarketRegime
    prices: dict[str, float]
    monthly_returns: dict[str, float] = Field(default_factory=dict)


class MarketHistoryWindow(BaseModel):
    """Rolling market history window supplied to MarketAnalysisAgent."""

    current_period: int
    expected_tickers: list[str]
    snapshots: list[MarketSnapshot] = Field(..., min_length=1)


class MarketAnalytics(BaseModel):
    """Validated statistical estimates and regime classification."""

    period: int
    regime: MarketRegime
    tickers: list[str]
    current_prices: dict[str, float]
    annualized_expected_returns: dict[str, float]
    annualized_volatilities: dict[str, float]
    covariance_matrix: list[list[float]]
    cross_asset_dispersion: float
    shock_flags: list[str] = Field(default_factory=list)
