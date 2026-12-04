"""MarketAnalysisAgent: validates prices, estimates moments, and flags shocks."""

import math

import numpy as np

from wealthpilot.agents.base import BaseAgent, MarketDataError
from wealthpilot.data.universe import ASSET_BY_TICKER
from wealthpilot.models.market import MarketAnalytics, MarketHistoryWindow


class MarketAnalysisAgent(BaseAgent[MarketHistoryWindow, MarketAnalytics]):
    """Processes rolling market price history into validated return and covariance estimates."""

    def __init__(
        self,
        lookback_window: int = 12,
        shrinkage_return_weight: float = 0.35,
        shrinkage_cov_alpha: float = 0.20,
    ) -> None:
        super().__init__("MarketAnalysisAgent")
        self.lookback_window = lookback_window
        self.shrinkage_return_weight = shrinkage_return_weight
        self.shrinkage_cov_alpha = shrinkage_cov_alpha

    def _execute(self, payload: MarketHistoryWindow) -> MarketAnalytics:
        snapshots = sorted(payload.snapshots, key=lambda s: s.period)
        if len(snapshots) < 2:
            raise MarketDataError("At least 2 snapshots are required to estimate returns.")

        current_snap = snapshots[-1]
        if current_snap.period != payload.current_period:
            matching = [s for s in snapshots if s.period == payload.current_period]
            if not matching:
                raise MarketDataError(
                    f"Missing market snapshot for current_period={payload.current_period}."
                )
            current_snap = matching[-1]
            snapshots = [s for s in snapshots if s.period <= payload.current_period]

        # Ensure contiguous recent lookback + current snapshot
        window_snaps = snapshots[-(self.lookback_window + 1) :]
        if len(window_snaps) < 2:
            raise MarketDataError("Insufficient market snapshots in lookback window.")

        tickers = list(payload.expected_tickers)
        for snap in window_snaps:
            for ticker in tickers:
                if ticker not in snap.prices:
                    raise MarketDataError(
                        f"Missing price for ticker '{ticker}' at period {snap.period}."
                    )
                price = snap.prices[ticker]
                if not isinstance(price, (int, float)) or not math.isfinite(price) or price <= 0.0:
                    raise MarketDataError(
                        f"Invalid price {price!r} for ticker '{ticker}' at period {snap.period}."
                    )

        price_matrix = np.array(
            [[snap.prices[t] for t in tickers] for snap in window_snaps],
            dtype=np.float64,
        )
        simple_returns = (price_matrix[1:] / price_matrix[:-1]) - 1.0
        latest_returns = simple_returns[-1]

        # Flag extreme single-month shocks (> 3x monthly prior sigma or > 15% absolute move)
        shock_flags: list[str] = []
        for idx, ticker in enumerate(tickers):
            prior_sigma = ASSET_BY_TICKER[ticker].annual_volatility / math.sqrt(12.0)
            move = float(latest_returns[idx])
            if abs(move) > max(3.0 * prior_sigma, 0.15):
                shock_flags.append(f"{ticker}:{move:+.2%}")

        # Shrinkage expected annual return toward structural prior
        prior_mu = np.array(
            [ASSET_BY_TICKER[t].expected_annual_return for t in tickers],
            dtype=np.float64,
        )
        sample_mu_annual = 12.0 * np.mean(simple_returns, axis=0)
        w = self.shrinkage_return_weight
        est_mu = (1.0 - w) * prior_mu + w * sample_mu_annual

        # Shrinkage annualized covariance matrix (guaranteed SPD)
        if simple_returns.shape[0] >= 2:
            sample_cov_annual = 12.0 * np.cov(simple_returns, rowvar=False, ddof=1)
            if sample_cov_annual.ndim == 0:
                sample_cov_annual = np.array([[float(sample_cov_annual)]], dtype=np.float64)
        else:
            prior_vols = np.array(
                [ASSET_BY_TICKER[t].annual_volatility for t in tickers], dtype=np.float64
            )
            sample_cov_annual = np.diag(prior_vols**2)

        diag_cov = np.diag(np.diag(sample_cov_annual))
        alpha = self.shrinkage_cov_alpha
        shrunk_cov = (1.0 - alpha) * sample_cov_annual + alpha * diag_cov
        # Numerical floor on diagonal to guarantee strict positive definiteness
        shrunk_cov = 0.5 * (shrunk_cov + shrunk_cov.T) + 1e-8 * np.eye(len(tickers))

        vols = np.sqrt(np.maximum(np.diag(shrunk_cov), 1e-12))
        dispersion = float(np.std(latest_returns))

        return MarketAnalytics(
            period=current_snap.period,
            regime=current_snap.regime,
            tickers=tickers,
            current_prices={t: float(current_snap.prices[t]) for t in tickers},
            annualized_expected_returns={t: float(v) for t, v in zip(tickers, est_mu)},
            annualized_volatilities={t: float(v) for t, v in zip(tickers, vols)},
            covariance_matrix=shrunk_cov.tolist(),
            cross_asset_dispersion=dispersion,
            shock_flags=shock_flags,
        )
