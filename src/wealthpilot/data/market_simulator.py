"""Reproducible 3-state Markov regime-switching market data generator."""

import numpy as np

from wealthpilot.data.universe import ASSET_UNIVERSE, TICKERS, build_correlation_matrix
from wealthpilot.models.enums import AssetClass, MarketRegime
from wealthpilot.models.market import MarketSnapshot

_REGIME_ORDER: tuple[MarketRegime, ...] = (
    MarketRegime.BULL,
    MarketRegime.NORMAL,
    MarketRegime.STRESS,
)

# Markov transition matrix over (BULL, NORMAL, STRESS)
_TRANSITION_MATRIX = np.array(
    [
        [0.80, 0.17, 0.03],
        [0.10, 0.84, 0.06],
        [0.05, 0.40, 0.55],
    ],
    dtype=np.float64,
)


def _regime_parameters(regime: MarketRegime) -> tuple[np.ndarray, np.ndarray]:
    """Return annualized drift vector and volatility vector conditioned on market regime."""
    mu = np.array([a.expected_annual_return for a in ASSET_UNIVERSE], dtype=np.float64)
    sigma = np.array([a.annual_volatility for a in ASSET_UNIVERSE], dtype=np.float64)

    for idx, asset in enumerate(ASSET_UNIVERSE):
        if regime == MarketRegime.BULL:
            if asset.asset_class in (AssetClass.EQUITY, AssetClass.REAL_ASSETS):
                mu[idx] *= 1.35
                sigma[idx] *= 0.85
        elif regime == MarketRegime.STRESS:
            if asset.asset_class == AssetClass.EQUITY:
                mu[idx] -= 0.14
                sigma[idx] *= 1.85
            elif asset.asset_class == AssetClass.REAL_ASSETS:
                mu[idx] -= 0.11
                sigma[idx] *= 1.70
            elif asset.ticker == "HY_CORP_BOND":
                mu[idx] -= 0.09
                sigma[idx] *= 1.65
            elif asset.ticker == "US_GOVT_LONG":
                mu[idx] += 0.03
                sigma[idx] *= 1.25
            elif asset.ticker == "GOLD_CMD":
                mu[idx] += 0.04
                sigma[idx] *= 1.20
    return mu, sigma


def generate_market_series(
    seed: int,
    warmup_months: int = 12,
    horizon_months: int = 24,
    initial_regime: MarketRegime = MarketRegime.NORMAL,
) -> list[MarketSnapshot]:
    """Generate deterministic monthly prices from t = -warmup_months to t = horizon_months - 1.

    Periods t < 0 form the historical warm-up window; periods t in [0, horizon_months - 1]
    form the active simulation horizon.
    """
    if warmup_months < 1 or horizon_months < 1:
        raise ValueError("warmup_months and horizon_months must both be >= 1.")

    rng = np.random.Generator(np.random.PCG64(seed))
    dt = 1.0 / 12.0
    sqrt_dt = np.sqrt(dt)

    # Precompute Cholesky factors per regime
    cholesky_by_regime: dict[MarketRegime, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for regime in _REGIME_ORDER:
        mu, sigma = _regime_parameters(regime)
        corr = build_correlation_matrix(regime)
        cov = np.outer(sigma, sigma) * corr
        chol = np.linalg.cholesky(cov)
        cholesky_by_regime[regime] = (mu, np.diag(cov), chol)

    prices = np.full(len(ASSET_UNIVERSE), 100.0, dtype=np.float64)
    regime_idx = _REGIME_ORDER.index(initial_regime)

    snapshots: list[MarketSnapshot] = []
    # Initial anchor snapshot at period = -warmup_months
    start_period = -warmup_months
    snapshots.append(
        MarketSnapshot(
            period=start_period,
            regime=_REGIME_ORDER[regime_idx],
            prices={t: float(round(p, 6)) for t, p in zip(TICKERS, prices)},
            monthly_returns={t: 0.0 for t in TICKERS},
        )
    )

    for period in range(start_period + 1, horizon_months):
        probs = _TRANSITION_MATRIX[regime_idx]
        regime_idx = int(rng.choice(len(_REGIME_ORDER), p=probs))
        regime = _REGIME_ORDER[regime_idx]

        mu, var_diag, chol = cholesky_by_regime[regime]
        z = rng.standard_normal(len(ASSET_UNIVERSE))
        log_ret = (mu - 0.5 * var_diag) * dt + sqrt_dt * (chol @ z)

        prev_prices = prices.copy()
        prices = prev_prices * np.exp(log_ret)
        simple_ret = (prices / prev_prices) - 1.0

        snapshots.append(
            MarketSnapshot(
                period=period,
                regime=regime,
                prices={t: float(round(p, 6)) for t, p in zip(TICKERS, prices)},
                monthly_returns={t: float(r) for t, r in zip(TICKERS, simple_ret)},
            )
        )

    return snapshots
