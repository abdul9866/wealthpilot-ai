"""Authoritative 12-asset multi-asset investment universe."""

import numpy as np

from wealthpilot.models.assets import AssetSpec
from wealthpilot.models.enums import AssetClass, MarketRegime

ASSET_UNIVERSE: tuple[AssetSpec, ...] = (
    AssetSpec(
        ticker="US_EQ_CORE",
        name="US Large Cap Core Equity",
        asset_class=AssetClass.EQUITY,
        expected_annual_return=0.085,
        annual_volatility=0.160,
        risk_tier=4,
        esg_score=72.0,
        liquidity_tier=1,
        transaction_cost_bps=5.0,
    ),
    AssetSpec(
        ticker="US_EQ_GROWTH",
        name="US Growth & Technology Equity",
        asset_class=AssetClass.EQUITY,
        expected_annual_return=0.105,
        annual_volatility=0.220,
        risk_tier=5,
        esg_score=70.0,
        liquidity_tier=1,
        transaction_cost_bps=5.0,
    ),
    AssetSpec(
        ticker="INTL_DEV_EQ",
        name="International Developed Equity",
        asset_class=AssetClass.EQUITY,
        expected_annual_return=0.078,
        annual_volatility=0.175,
        risk_tier=4,
        esg_score=78.0,
        liquidity_tier=1,
        transaction_cost_bps=5.0,
    ),
    AssetSpec(
        ticker="EM_EQ",
        name="Emerging Markets Equity",
        asset_class=AssetClass.EQUITY,
        expected_annual_return=0.095,
        annual_volatility=0.240,
        risk_tier=5,
        esg_score=58.0,
        liquidity_tier=2,
        transaction_cost_bps=15.0,
    ),
    AssetSpec(
        ticker="US_TREAS_SHORT",
        name="US Short-Term Treasury (1-3Y)",
        asset_class=AssetClass.FIXED_INCOME,
        expected_annual_return=0.038,
        annual_volatility=0.022,
        risk_tier=1,
        esg_score=85.0,
        liquidity_tier=1,
        transaction_cost_bps=5.0,
    ),
    AssetSpec(
        ticker="US_GOVT_LONG",
        name="US Long-Term Treasury (10-20Y)",
        asset_class=AssetClass.FIXED_INCOME,
        expected_annual_return=0.046,
        annual_volatility=0.105,
        risk_tier=3,
        esg_score=85.0,
        liquidity_tier=1,
        transaction_cost_bps=5.0,
    ),
    AssetSpec(
        ticker="IG_CORP_BOND",
        name="Investment Grade Corporate Bond",
        asset_class=AssetClass.FIXED_INCOME,
        expected_annual_return=0.052,
        annual_volatility=0.068,
        risk_tier=2,
        esg_score=74.0,
        liquidity_tier=1,
        transaction_cost_bps=5.0,
    ),
    AssetSpec(
        ticker="HY_CORP_BOND",
        name="High Yield Corporate Bond",
        asset_class=AssetClass.FIXED_INCOME,
        expected_annual_return=0.068,
        annual_volatility=0.115,
        risk_tier=4,
        esg_score=52.0,
        liquidity_tier=2,
        transaction_cost_bps=15.0,
    ),
    AssetSpec(
        ticker="TIPS_INFL",
        name="US Treasury Inflation-Protected Securities",
        asset_class=AssetClass.FIXED_INCOME,
        expected_annual_return=0.041,
        annual_volatility=0.050,
        risk_tier=2,
        esg_score=85.0,
        liquidity_tier=1,
        transaction_cost_bps=5.0,
    ),
    AssetSpec(
        ticker="REIT_GLOBAL",
        name="Global Real Estate Investment Trust",
        asset_class=AssetClass.REAL_ASSETS,
        expected_annual_return=0.074,
        annual_volatility=0.185,
        risk_tier=4,
        esg_score=68.0,
        liquidity_tier=2,
        transaction_cost_bps=15.0,
    ),
    AssetSpec(
        ticker="GOLD_CMD",
        name="Gold & Precious Metals",
        asset_class=AssetClass.COMMODITIES,
        expected_annual_return=0.048,
        annual_volatility=0.145,
        risk_tier=3,
        esg_score=60.0,
        liquidity_tier=1,
        transaction_cost_bps=5.0,
    ),
    AssetSpec(
        ticker="CASH_MMF",
        name="Treasury Money Market Fund",
        asset_class=AssetClass.CASH,
        expected_annual_return=0.034,
        annual_volatility=0.004,
        risk_tier=1,
        esg_score=90.0,
        liquidity_tier=1,
        transaction_cost_bps=0.0,
    ),
)

TICKERS: tuple[str, ...] = tuple(asset.ticker for asset in ASSET_UNIVERSE)
ASSET_BY_TICKER: dict[str, AssetSpec] = {asset.ticker: asset for asset in ASSET_UNIVERSE}
CASH_TICKER: str = "CASH_MMF"

# 3-factor loadings [Equity Growth, Rates/Duration, Inflation/Real-Asset]
# Every row norm^2 < 1.0, ensuring R = B @ B.T + diag(1 - row_sum_sq) is strictly SPD.
_BASE_FACTOR_LOADINGS = np.array(
    [
        [0.88, -0.10, 0.05],   # US_EQ_CORE
        [0.90, -0.15, 0.00],   # US_EQ_GROWTH
        [0.82, -0.05, 0.10],   # INTL_DEV_EQ
        [0.76, -0.05, 0.22],   # EM_EQ
        [-0.10, 0.65, -0.05],  # US_TREAS_SHORT
        [-0.15, 0.90, -0.10],  # US_GOVT_LONG
        [0.32, 0.72, 0.15],    # IG_CORP_BOND
        [0.65, 0.25, 0.25],    # HY_CORP_BOND
        [0.05, 0.68, 0.45],    # TIPS_INFL
        [0.68, 0.15, 0.35],    # REIT_GLOBAL
        [0.05, 0.20, 0.72],    # GOLD_CMD
        [0.00, 0.15, 0.00],    # CASH_MMF
    ],
    dtype=np.float64,
)

_STRESS_FACTOR_LOADINGS = np.array(
    [
        [0.92, -0.25, 0.05],   # US_EQ_CORE
        [0.93, -0.25, 0.00],   # US_EQ_GROWTH
        [0.89, -0.22, 0.08],   # INTL_DEV_EQ
        [0.85, -0.20, 0.15],   # EM_EQ
        [-0.25, 0.65, -0.05],  # US_TREAS_SHORT (flight to safety)
        [-0.32, 0.88, -0.10],  # US_GOVT_LONG (flight to safety)
        [0.45, 0.62, 0.10],    # IG_CORP_BOND
        [0.78, 0.10, 0.20],    # HY_CORP_BOND (credit widens with equity)
        [-0.05, 0.68, 0.42],   # TIPS_INFL
        [0.78, 0.05, 0.28],    # REIT_GLOBAL
        [-0.10, 0.28, 0.75],   # GOLD_CMD
        [0.00, 0.15, 0.00],    # CASH_MMF
    ],
    dtype=np.float64,
)


def build_correlation_matrix(regime: MarketRegime) -> np.ndarray:
    """Construct a guaranteed symmetric positive-definite correlation matrix for a regime."""
    loadings = (
        _STRESS_FACTOR_LOADINGS if regime == MarketRegime.STRESS else _BASE_FACTOR_LOADINGS
    )
    corr = loadings @ loadings.T
    diag_sq = np.sum(loadings**2, axis=1)
    np.fill_diagonal(corr, 1.0)
    # Verify idiosyncratic diagonal > 0
    if np.any(diag_sq >= 1.0):
        raise ValueError("Invalid factor loadings: row norm^2 must be < 1.0.")
    return corr
