"""RiskEvaluationAgent: independent pre/post-trade risk, VaR, ES, and stress evaluation."""

import math

import numpy as np
from pydantic import BaseModel
from scipy.stats import norm

from wealthpilot.agents.base import BaseAgent
from wealthpilot.data.universe import ASSET_BY_TICKER, CASH_TICKER, TICKERS
from wealthpilot.models.client import ClientProfile
from wealthpilot.models.compliance import RiskAssessment
from wealthpilot.models.enums import AssetClass, RiskVerdict, TradeSide
from wealthpilot.models.market import MarketAnalytics
from wealthpilot.models.portfolio import PortfolioState, TradeBatchProposal


class RiskEvaluationInput(BaseModel):
    profile: ClientProfile
    market: MarketAnalytics
    portfolio: PortfolioState
    proposal: TradeBatchProposal


class RiskEvaluationAgent(BaseAgent[RiskEvaluationInput, RiskAssessment]):
    """Evaluates volatility, parametric VaR/ES, HHI, drawdown, and equity stress losses."""

    def __init__(self) -> None:
        super().__init__("RiskEvaluationAgent")

    def _execute(self, payload: RiskEvaluationInput) -> RiskAssessment:
        profile = payload.profile
        market = payload.market
        portfolio = payload.portfolio
        proposal = payload.proposal
        prices = market.current_prices

        pre_weights = self._compute_weights(portfolio.cash, portfolio.positions, prices)

        # Simulate projected post-trade cash and positions
        sim_cash = portfolio.cash
        sim_pos = dict(portfolio.positions)
        for order in proposal.orders:
            notional = order.quantity * prices.get(order.ticker, order.reference_price)
            bps = ASSET_BY_TICKER[order.ticker].transaction_cost_bps if order.ticker in ASSET_BY_TICKER else 0.0
            cost = notional * (bps / 10_000.0)
            if order.side == TradeSide.SELL:
                sim_pos[order.ticker] = max(0.0, sim_pos.get(order.ticker, 0.0) - order.quantity)
                sim_cash += notional - cost
            else:
                sim_pos[order.ticker] = sim_pos.get(order.ticker, 0.0) + order.quantity
                sim_cash -= notional + cost

        post_weights = self._compute_weights(max(0.0, sim_cash), sim_pos, prices)

        mu = np.array(
            [market.annualized_expected_returns[t] for t in TICKERS], dtype=np.float64
        )
        cov = np.array(market.covariance_matrix, dtype=np.float64)

        pre_vol = float(np.sqrt(max(0.0, float(pre_weights @ cov @ pre_weights))))
        post_vol = float(np.sqrt(max(0.0, float(post_weights @ cov @ post_weights))))
        post_ret = float(post_weights @ mu)

        mu_m = post_ret / 12.0
        sigma_m = post_vol / math.sqrt(12.0)
        z_95 = float(norm.ppf(0.05))  # -1.64485
        pdf_95 = float(norm.pdf(z_95))

        parametric_var_95 = max(0.0, -(mu_m + z_95 * sigma_m))
        expected_shortfall_95 = max(0.0, -(mu_m - sigma_m * (pdf_95 / 0.05)))

        # Stress test: -15% equity, -12% REIT, -8% HY corporate, +2% long treasury
        stress_shocks = np.zeros(len(TICKERS), dtype=np.float64)
        for idx, t in enumerate(TICKERS):
            asset = ASSET_BY_TICKER[t]
            if asset.asset_class == AssetClass.EQUITY:
                stress_shocks[idx] = -0.15
            elif asset.asset_class == AssetClass.REAL_ASSETS:
                stress_shocks[idx] = -0.12
            elif t == "HY_CORP_BOND":
                stress_shocks[idx] = -0.08
            elif t == "US_GOVT_LONG":
                stress_shocks[idx] = 0.02
        stress_loss_pct = float(max(0.0, -float(post_weights @ stress_shocks)))

        # HHI excludes cash or includes all? Standard portfolio HHI over weights
        hhi = float(np.sum(post_weights**2))

        nav = portfolio.market_value(prices)
        hwm = max(portfolio.high_water_mark, nav)
        current_dd = (hwm - nav) / hwm if hwm > 0.0 else 0.0

        pre_eq = sum(
            pre_weights[i]
            for i, t in enumerate(TICKERS)
            if ASSET_BY_TICKER[t].asset_class == AssetClass.EQUITY
        )
        post_eq = sum(
            post_weights[i]
            for i, t in enumerate(TICKERS)
            if ASSET_BY_TICKER[t].asset_class == AssetClass.EQUITY
        )

        reasons: list[str] = []
        verdict = RiskVerdict.APPROVE

        if post_vol > profile.max_annual_volatility + 1e-4:
            verdict = RiskVerdict.VETO
            reasons.append(
                f"Post-trade volatility {post_vol:.4f} exceeds limit {profile.max_annual_volatility:.4f}."
            )
        elif current_dd >= profile.max_drawdown_tolerance and post_eq > pre_eq + 0.02:
            verdict = RiskVerdict.SCALE_DOWN
            reasons.append(
                f"Current drawdown {current_dd:.2%} reached tolerance {profile.max_drawdown_tolerance:.2%}; "
                "halting equity risk expansion."
            )

        return RiskAssessment(
            account_id=profile.account_id,
            period=market.period,
            verdict=verdict,
            pre_trade_volatility=pre_vol,
            post_trade_volatility=post_vol,
            parametric_var_95=parametric_var_95,
            expected_shortfall_95=expected_shortfall_95,
            stress_test_loss_pct=stress_loss_pct,
            herfindahl_index=hhi,
            current_drawdown=current_dd,
            reasons=reasons,
        )

    @staticmethod
    def _compute_weights(
        cash: float, positions: dict[str, float], prices: dict[str, float]
    ) -> np.ndarray:
        vals = np.array(
            [
                (positions.get(t, 0.0) * prices.get(t, 0.0)) + (cash if t == CASH_TICKER else 0.0)
                for t in TICKERS
            ],
            dtype=np.float64,
        )
        total = float(np.sum(vals))
        if total <= 0.0:
            w = np.zeros(len(TICKERS), dtype=np.float64)
            w[TICKERS.index(CASH_TICKER)] = 1.0
            return w
        return vals / total
