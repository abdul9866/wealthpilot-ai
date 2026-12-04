"""Asset specification schema."""

from pydantic import BaseModel, Field

from wealthpilot.models.enums import AssetClass


class AssetSpec(BaseModel):
    """Immutable definition of an investable asset in the universe."""

    ticker: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    asset_class: AssetClass
    expected_annual_return: float = Field(..., gt=-1.0, lt=1.0)
    annual_volatility: float = Field(..., gt=0.0, lt=2.0)
    risk_tier: int = Field(..., ge=1, le=5)
    esg_score: float = Field(..., ge=0.0, le=100.0)
    liquidity_tier: int = Field(..., ge=1, le=3)
    transaction_cost_bps: float = Field(..., ge=0.0, le=500.0)
