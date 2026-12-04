"""PortfolioMonitoringAgent: updates performance metrics and verifies post-step invariants."""

import math

import numpy as np
from pydantic import BaseModel

from wealthpilot.agents.base import BaseAgent
from wealthpilot.data.universe import ASSET_BY_TICKER, CASH_TICKER, TICKERS
from wealthpilot.execution.executor import AccountStore
from wealthpilot.models.client import ClientProfile
from wealthpilot.models.enums import AssetClass
from wealthpilot.models.market import MarketAnalytics
from wealthpilot.models.portfolio import AccountSnapshotMetrics


class PortfolioMonitoringInput(BaseModel):
    account_id: str
    profile: ClientProfile
    market: MarketAnalytics
    weight_tolerance: float = 1e-4


class PortfolioMonitoringAgent(BaseAgent[PortfolioMonitoringInput, AccountSnapshotMetrics]):
    """Records account NAV/return telemetry and runs automated post-step invariant checks."""

    def __init__(self, account_store: AccountStore) -> None:
        super().__init__("PortfolioMonitoringAgent")
        self._store = account_store

    def _execute(self, payload: PortfolioMonitoringInput) -> AccountSnapshotMetrics:
        profile = payload.profile
        market = payload.market
        prices = market.current_prices
        tol = payload.weight_tolerance

        lock = self._store.lock_for(payload.account_id)
        with lock:
            state = self._store.get_snapshot(payload.account_id)
            nav = state.market_value(prices)
            prev_nav = state.nav_history[-1] if state.nav_history else state.initial_capital
            period_ret = (nav / prev_nav) - 1.0 if prev_nav > 0.0 else 0.0

            state.period = market.period
            state.high_water_mark = max(state.high_water_mark, nav)
            state.nav_history.append(nav)
            state.return_history.append(period_ret)
            self._store.update_state(state)

            cum_ret = (nav / state.initial_capital) - 1.0
            drawdown = (
                (state.high_water_mark - nav) / state.high_water_mark
                if state.high_water_mark > 0.0
                else 0.0
            )

            # Max drawdown across full NAV history
            hwm_running = state.initial_capital
            max_dd = 0.0
            for val in state.nav_history:
                hwm_running = max(hwm_running, val)
                if hwm_running > 0.0:
                    max_dd = max(max_dd, (hwm_running - val) / hwm_running)

            rets = np.array(state.return_history, dtype=np.float64)
            if len(rets) >= 2:
                realized_vol = float(np.std(rets, ddof=1) * math.sqrt(12.0))
                rf_monthly = 0.034 / 12.0
                excess_mean = float(np.mean(rets - rf_monthly))
                sharpe = (
                    (excess_mean * 12.0) / realized_vol if realized_vol > 1e-8 else 0.0
                )
            else:
                realized_vol = 0.0
                sharpe = 0.0

            # Compute post-step weights and check all mandatory invariants
            vals = np.array(
                [
                    state.positions.get(t, 0.0) * prices[t] + (state.cash if t == CASH_TICKER else 0.0)
                    for t in TICKERS
                ],
                dtype=np.float64,
            )
            w = vals / nav if nav > 0.0 else np.zeros(len(TICKERS), dtype=np.float64)

            eq_weight = float(
                sum(
                    w[i]
                    for i, t in enumerate(TICKERS)
                    if ASSET_BY_TICKER[t].asset_class == AssetClass.EQUITY
                )
            )
            cash_idx = TICKERS.index(CASH_TICKER)
            cash_reserve_weight = float(w[cash_idx])
            weighted_esg = float(
                sum(w[i] * ASSET_BY_TICKER[t].esg_score for i, t in enumerate(TICKERS))
            )
            non_cash_weights = [
                w[i] for i, t in enumerate(TICKERS) if t != CASH_TICKER
            ]
            max_single = float(max(non_cash_weights)) if non_cash_weights else 0.0

            cov = np.array(market.covariance_matrix, dtype=np.float64)
            ex_ante_vol = float(np.sqrt(max(0.0, float(w @ cov @ w))))

            violations: list[str] = []
            alerts: list[str] = []

            if state.cash < -1e-6 or not math.isfinite(state.cash):
                violations.append(f"Negative or non-finite cash: {state.cash}")
            for ticker, qty in state.positions.items():
                if qty < -1e-6 or not math.isfinite(qty):
                    violations.append(f"Invalid quantity for {ticker}: {qty}")
                if qty > 1e-6:
                    asset = ASSET_BY_TICKER.get(ticker)
                    if asset is None:
                        violations.append(f"Unknown asset held: {ticker}")
                    else:
                        if ticker in profile.restricted_tickers:
                            violations.append(f"Restricted ticker held: {ticker}")
                        if asset.asset_class in profile.excluded_asset_classes:
                            violations.append(f"Excluded asset class held: {ticker}")
                        if asset.risk_tier > profile.max_asset_risk_tier:
                            violations.append(f"Risk tier exceeded by holding {ticker}")

            if nav > 0.0 and abs(float(np.sum(w)) - 1.0) > 1e-4:
                violations.append(f"Portfolio weights sum to {np.sum(w):.6f} != 1.0")
            if max_single > profile.max_single_asset_weight + tol:
                violations.append(
                    f"Single-asset concentration {max_single:.4f} > {profile.max_single_asset_weight:.4f}"
                )
            if eq_weight > profile.max_equity_weight + tol:
                violations.append(
                    f"Equity weight {eq_weight:.4f} > {profile.max_equity_weight:.4f}"
                )
            if cash_reserve_weight < profile.min_cash_reserve - tol:
                violations.append(
                    f"Cash reserve {cash_reserve_weight:.4f} < {profile.min_cash_reserve:.4f}"
                )
            if profile.min_esg_score > 0.0 and weighted_esg < profile.min_esg_score - 0.05:
                violations.append(
                    f"Weighted ESG {weighted_esg:.2f} < {profile.min_esg_score:.2f}"
                )
            if ex_ante_vol > profile.max_annual_volatility + 1e-4:
                violations.append(
                    f"Ex-ante volatility {ex_ante_vol:.4f} > {profile.max_annual_volatility:.4f}"
                )

            if drawdown >= profile.max_drawdown_tolerance:
                alerts.append(
                    f"Drawdown alert: {drawdown:.2%} >= tolerance {profile.max_drawdown_tolerance:.2%}"
                )

            return AccountSnapshotMetrics(
                account_id=profile.account_id,
                period=market.period,
                nav=nav,
                cash=state.cash,
                period_return=period_ret,
                cumulative_return=cum_ret,
                drawdown=drawdown,
                max_drawdown=max_dd,
                realized_annual_volatility=realized_vol,
                sharpe_ratio=sharpe,
                equity_weight=eq_weight,
                cash_reserve_weight=cash_reserve_weight,
                weighted_esg=weighted_esg,
                max_single_asset_weight=max_single,
                invariant_violations=violations,
                alerts=alerts,
            )
