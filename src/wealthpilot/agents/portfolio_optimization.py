"""PortfolioOptimizationAgent: constrained MVO with turnover control and defensive fallback."""

import numpy as np
from pydantic import BaseModel
from scipy.optimize import linprog, minimize

from wealthpilot.agents.base import BaseAgent, SCIPY_SOLVER_LOCK
from wealthpilot.data.universe import ASSET_BY_TICKER, ASSET_UNIVERSE, CASH_TICKER, TICKERS
from wealthpilot.models.client import ClientProfile, ClientSuitabilityPolicy
from wealthpilot.models.enums import AssetClass, TradeSide
from wealthpilot.models.market import MarketAnalytics
from wealthpilot.models.portfolio import (
    PortfolioState,
    TargetAllocation,
    TradeBatchProposal,
    TradeOrder,
)


class PortfolioOptimizationInput(BaseModel):
    profile: ClientProfile
    policy: ClientSuitabilityPolicy
    market: MarketAnalytics
    portfolio: PortfolioState
    min_trade_notional: float = 100.0
    turnover_penalty: float = 0.05
    volatility_safety_margin: float = 0.99
    max_solver_iterations: int = 250
    equity_cap_override: float | None = None
    attempt_id: int = 0


class PortfolioOptimizationAgent(BaseAgent[PortfolioOptimizationInput, TradeBatchProposal]):
    """Computes risk-constrained target weights and cash-aware rebalance orders."""

    def __init__(self) -> None:
        super().__init__("PortfolioOptimizationAgent")

    def _execute(self, payload: PortfolioOptimizationInput) -> TradeBatchProposal:
        profile = payload.profile
        policy = payload.policy
        market = payload.market
        portfolio = payload.portfolio
        prices = market.current_prices
        nav = portfolio.market_value(prices)

        proposal_id = f"PROP-{profile.account_id}-P{market.period:02d}-A{payload.attempt_id}"

        # Current weight vector aligned with TICKERS (uninvested cash included in CASH_MMF bucket for drift)
        w_curr = np.zeros(len(TICKERS), dtype=np.float64)
        if nav > 0.0:
            for idx, ticker in enumerate(TICKERS):
                pos_val = portfolio.positions.get(ticker, 0.0) * prices[ticker]
                if ticker == CASH_TICKER:
                    pos_val += portfolio.cash
                w_curr[idx] = pos_val / nav

        if not policy.is_feasible or nav <= 0.0:
            target = TargetAllocation(
                account_id=profile.account_id,
                period=market.period,
                target_weights={t: float(w_curr[i]) for i, t in enumerate(TICKERS)},
                expected_annual_return=0.0,
                expected_annual_volatility=0.0,
                solver_status="INFEASIBLE_MANDATE",
                used_defensive_fallback=False,
                rebalance_triggered=False,
                rationale="; ".join(policy.infeasibility_reasons) or "Zero NAV",
            )
            return TradeBatchProposal(
                proposal_id=proposal_id,
                account_id=profile.account_id,
                period=market.period,
                target_allocation=target,
                orders=[],
            )

        mu = np.array(
            [market.annualized_expected_returns[t] for t in TICKERS], dtype=np.float64
        )
        cov = np.array(market.covariance_matrix, dtype=np.float64)
        eq_mask = np.array(
            [1.0 if ASSET_BY_TICKER[t].asset_class == AssetClass.EQUITY else 0.0 for t in TICKERS],
            dtype=np.float64,
        )
        esg_vec = np.array([ASSET_BY_TICKER[t].esg_score for t in TICKERS], dtype=np.float64)

        # Apply tiny interior safety margin on non-cash upper bounds & equity cap when feasible
        opt_bounds = []
        for t in TICKERS:
            lo = policy.lower_bounds[t]
            hi = policy.upper_bounds[t]
            if t != CASH_TICKER and hi > lo + 0.002:
                hi = max(lo, hi - 0.002)
            elif t == CASH_TICKER and lo > 0.0 and lo + 0.002 <= hi:
                lo = min(hi, lo + 0.001)
            opt_bounds.append((lo, hi))
        if sum(hi for _, hi in opt_bounds) < 1.0 + 1e-6:
            opt_bounds = [(policy.lower_bounds[t], policy.upper_bounds[t]) for t in TICKERS]

        max_eq = (
            min(policy.effective_max_equity_weight, payload.equity_cap_override)
            if payload.equity_cap_override is not None
            else policy.effective_max_equity_weight
        )
        if max_eq > 0.005 and sum(hi for t, (_, hi) in zip(TICKERS, opt_bounds) if ASSET_BY_TICKER[t].asset_class != AssetClass.EQUITY) >= 1.0 - (max_eq - 0.002):
            max_eq = max_eq - 0.002
        bounds = opt_bounds

        # 1. Construct a minimum-risk feasible interior starting point analytically
        # (avoids spawning HiGHS C++ threads on every account-month); fallback to LP only if needed.
        cash_idx = TICKERS.index(CASH_TICKER)
        w_safe = self._construct_safe_start(
            bounds=bounds,
            eq_mask=eq_mask,
            max_eq=max_eq,
            esg_vec=esg_vec,
            min_esg=policy.effective_min_esg_score,
            cash_idx=cash_idx,
        )
        if w_safe is None:
            c_lp = np.zeros(len(TICKERS), dtype=np.float64)
            c_lp[cash_idx] = -1.0
            a_ub_rows = [eq_mask]
            b_ub_vals = [max_eq]
            if policy.effective_min_esg_score > 0.0:
                a_ub_rows.append(-esg_vec)
                b_ub_vals.append(-policy.effective_min_esg_score)
            with SCIPY_SOLVER_LOCK:
                lp_res = linprog(
                    c=c_lp,
                    A_ub=np.vstack(a_ub_rows),
                    b_ub=np.array(b_ub_vals, dtype=np.float64),
                    A_eq=np.ones((1, len(TICKERS)), dtype=np.float64),
                    b_eq=np.array([1.0], dtype=np.float64),
                    bounds=bounds,
                )
            if not lp_res.success:
                target = TargetAllocation(
                    account_id=profile.account_id,
                    period=market.period,
                    target_weights={t: float(w_curr[i]) for i, t in enumerate(TICKERS)},
                    expected_annual_return=0.0,
                    expected_annual_volatility=0.0,
                    solver_status="LP_FEASIBILITY_FAILED",
                    used_defensive_fallback=False,
                    rebalance_triggered=False,
                    rationale="Unable to find feasible starting portfolio.",
                )
                return TradeBatchProposal(
                    proposal_id=proposal_id,
                    account_id=profile.account_id,
                    period=market.period,
                    target_allocation=target,
                    orders=[],
                )
            w_safe = np.clip(lp_res.x, [b[0] for b in bounds], [b[1] for b in bounds])
            w_safe = w_safe / np.sum(w_safe)

        vol_ceiling = policy.effective_max_volatility * payload.volatility_safety_margin
        var_ceiling = vol_ceiling**2

        ones_vec = np.ones(len(TICKERS), dtype=np.float64)
        constraints: list[dict] = [
            {"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0), "jac": lambda w: ones_vec},
            {"type": "ineq", "fun": lambda w: max_eq - float(eq_mask @ w), "jac": lambda w: -eq_mask},
            {
                "type": "ineq",
                "fun": lambda w: var_ceiling - float(w @ cov @ w),
                "jac": lambda w: -2.0 * (cov @ w),
            },
        ]
        if policy.effective_min_esg_score > 0.0:
            constraints.append(
                {
                    "type": "ineq",
                    "fun": lambda w: float(esg_vec @ w) - policy.effective_min_esg_score,
                    "jac": lambda w: esg_vec,
                }
            )

        lam = policy.effective_risk_aversion
        gamma = payload.turnover_penalty

        def mvo_objective(w: np.ndarray) -> float:
            ret_term = float(w @ mu)
            risk_term = 0.5 * lam * float(w @ cov @ w)
            turn_term = gamma * float(np.sum((w - w_curr) ** 2))
            return -(ret_term - risk_term - turn_term)

        def mvo_grad(w: np.ndarray) -> np.ndarray:
            return -(mu - lam * (cov @ w) - 2.0 * gamma * (w - w_curr))

        with SCIPY_SOLVER_LOCK:
            res = minimize(
                mvo_objective,
                x0=w_safe,
                jac=mvo_grad,
                method="SLSQP",
                bounds=bounds,
                constraints=constraints,
                options={"maxiter": payload.max_solver_iterations, "ftol": 1e-9},
            )

        used_fallback = False
        solver_status = "OPTIMAL"

        w_opt = res.x if res.success else w_safe
        if not self._is_valid_weights(
            w_opt, bounds, eq_mask, max_eq, esg_vec, policy.effective_min_esg_score, cov, policy.effective_max_volatility
        ):
            # Defensive fallback: minimize portfolio variance under linear constraints
            used_fallback = True
            min_var_constraints = [c for c in constraints if c is not constraints[2]]
            with SCIPY_SOLVER_LOCK:
                res_mv = minimize(
                    lambda w: float(w @ cov @ w),
                    x0=w_safe,
                    jac=lambda w: 2.0 * (cov @ w),
                    method="SLSQP",
                    bounds=bounds,
                    constraints=min_var_constraints,
                    options={"maxiter": payload.max_solver_iterations, "ftol": 1e-9},
                )
            if res_mv.success and self._is_valid_weights(
                res_mv.x,
                bounds,
                eq_mask,
                max_eq,
                esg_vec,
                policy.effective_min_esg_score,
                cov,
                policy.effective_max_volatility,
            ):
                w_opt = res_mv.x
                solver_status = "MIN_VARIANCE_FALLBACK"
            else:
                w_opt = w_safe
                solver_status = "MAX_CASH_SAFE_FALLBACK"

        # Clean tiny numerical dust without breaking lower/upper bounds
        w_opt = self._clean_weights(w_opt, bounds, cash_idx)

        exp_ret = float(w_opt @ mu)
        exp_vol = float(np.sqrt(max(0.0, float(w_opt @ cov @ w_opt))))

        # Determine whether rebalance is triggered
        current_breach = self._has_current_breach(
            w_curr, policy, eq_mask, esg_vec, cov, portfolio
        )
        max_drift = float(np.max(np.abs(w_curr - w_opt)))
        is_initial = portfolio.period == 0 and sum(portfolio.positions.values()) == 0.0
        rebalance_triggered = (
            is_initial
            or current_breach
            or max_drift >= profile.rebalance_drift_threshold
        )

        target = TargetAllocation(
            account_id=profile.account_id,
            period=market.period,
            target_weights={t: float(w_opt[i]) for i, t in enumerate(TICKERS)},
            expected_annual_return=exp_ret,
            expected_annual_volatility=exp_vol,
            solver_status=solver_status,
            used_defensive_fallback=used_fallback,
            rebalance_triggered=rebalance_triggered,
            rationale=(
                f"regime={market.regime.value}, max_drift={max_drift:.4f}, "
                f"breach_repair={current_breach}"
            ),
        )

        if not rebalance_triggered:
            return TradeBatchProposal(
                proposal_id=proposal_id,
                account_id=profile.account_id,
                period=market.period,
                target_allocation=target,
                orders=[],
            )

        orders = self._generate_orders(
            account_id=profile.account_id,
            period=market.period,
            attempt_id=payload.attempt_id,
            nav=nav,
            portfolio=portfolio,
            prices=prices,
            w_target=w_opt,
            policy=policy,
            min_trade_notional=1.0 if current_breach else min(payload.min_trade_notional, max(1.0, 0.002 * nav)),
        )

        return TradeBatchProposal(
            proposal_id=proposal_id,
            account_id=profile.account_id,
            period=market.period,
            target_allocation=target,
            orders=orders,
        )

    @staticmethod
    def _is_valid_weights(
        w: np.ndarray,
        bounds: list[tuple[float, float]],
        eq_mask: np.ndarray,
        max_eq: float,
        esg_vec: np.ndarray,
        min_esg: float,
        cov: np.ndarray,
        max_vol: float,
    ) -> bool:
        if np.any(~np.isfinite(w)):
            return False
        if abs(float(np.sum(w)) - 1.0) > 1e-4:
            return False
        for val, (lo, hi) in zip(w, bounds):
            if val < lo - 1e-5 or val > hi + 1e-5:
                return False
        if float(eq_mask @ w) > max_eq + 1e-4:
            return False
        if min_esg > 0.0 and float(esg_vec @ w) < min_esg - 1e-3:
            return False
        vol = float(np.sqrt(max(0.0, float(w @ cov @ w))))
        if vol > max_vol + 1e-5:
            return False
        return True

    @staticmethod
    def _clean_weights(
        w: np.ndarray, bounds: list[tuple[float, float]], cash_idx: int
    ) -> np.ndarray:
        cleaned = np.clip(w, [b[0] for b in bounds], [b[1] for b in bounds])
        for i in range(len(cleaned)):
            if cleaned[i] < 1e-6 and bounds[i][0] == 0.0:
                cleaned[i] = 0.0
        diff = 1.0 - float(np.sum(cleaned))
        lo_c, hi_c = bounds[cash_idx]
        if lo_c <= cleaned[cash_idx] + diff <= hi_c:
            cleaned[cash_idx] += diff
        else:
            cleaned = cleaned / np.sum(cleaned)
        return cleaned

    @staticmethod
    def _has_current_breach(
        w_curr: np.ndarray,
        policy: ClientSuitabilityPolicy,
        eq_mask: np.ndarray,
        esg_vec: np.ndarray,
        cov: np.ndarray,
        portfolio: PortfolioState,
    ) -> bool:
        for i, ticker in enumerate(TICKERS):
            if ticker not in policy.eligible_tickers and portfolio.positions.get(ticker, 0.0) > 1e-9:
                return True
            if w_curr[i] > policy.upper_bounds[ticker] + 1e-4:
                return True
            if w_curr[i] < policy.lower_bounds[ticker] - 1e-4:
                return True
        if float(eq_mask @ w_curr) > policy.effective_max_equity_weight + 1e-4:
            return True
        if policy.effective_min_esg_score > 0.0 and float(esg_vec @ w_curr) < policy.effective_min_esg_score - 1e-3:
            return True
        curr_vol = float(np.sqrt(max(0.0, float(w_curr @ cov @ w_curr))))
        if curr_vol > policy.effective_max_volatility + 1e-4:
            return True
        return False

    @staticmethod
    def _generate_orders(
        account_id: str,
        period: int,
        attempt_id: int,
        nav: float,
        portfolio: PortfolioState,
        prices: dict[str, float],
        w_target: np.ndarray,
        policy: ClientSuitabilityPolicy,
        min_trade_notional: float,
    ) -> list[TradeOrder]:
        # Pass 1: estimate transaction cost of full move
        est_cost_pass1 = 0.0
        for i, ticker in enumerate(TICKERS):
            curr_val = portfolio.positions.get(ticker, 0.0) * prices[ticker]
            target_val = float(w_target[i]) * nav
            bps = ASSET_BY_TICKER[ticker].transaction_cost_bps
            est_cost_pass1 += abs(target_val - curr_val) * (bps / 10_000.0)

        # Pass 2: reserve cost buffer so cash remains strictly >= 0 after all orders settle
        investable_nav = max(0.0, nav - est_cost_pass1 * 1.05 - 0.05)

        sells: list[TradeOrder] = []
        raw_buys: list[tuple[str, float, float, float]] = []

        for i, ticker in enumerate(TICKERS):
            price = prices[ticker]
            curr_qty = portfolio.positions.get(ticker, 0.0)
            curr_val = curr_qty * price
            curr_w = curr_val / nav if nav > 0.0 else 0.0
            target_val = float(w_target[i]) * investable_nav
            delta_val = target_val - curr_val

            must_liquidate = ticker not in policy.eligible_tickers and curr_qty > 1e-9
            is_limit_repair = (
                (ticker != CASH_TICKER and curr_w > policy.upper_bounds[ticker] - 1e-4)
                or (ticker == CASH_TICKER and curr_w + (portfolio.cash / nav if nav > 0 else 0.0) < policy.lower_bounds[ticker] + 1e-4)
            )
            if not must_liquidate and not is_limit_repair and abs(delta_val) < min_trade_notional:
                continue

            bps = ASSET_BY_TICKER[ticker].transaction_cost_bps
            if delta_val < 0.0 or must_liquidate:
                sell_qty = curr_qty if must_liquidate else min(curr_qty, abs(delta_val) / price)
                sell_qty = float(round(sell_qty, 6))
                if sell_qty <= 1e-9:
                    continue
                notional = sell_qty * price
                cost = notional * (bps / 10_000.0)
                oid = f"ORD-{account_id}-P{period:02d}-A{attempt_id}-{ticker}-SELL"
                sells.append(
                    TradeOrder(
                        order_id=oid,
                        idempotency_key=f"IDEM-{oid}",
                        account_id=account_id,
                        period=period,
                        ticker=ticker,
                        side=TradeSide.SELL,
                        quantity=sell_qty,
                        reference_price=price,
                        estimated_notional=notional,
                        estimated_cost=cost,
                    )
                )
            elif delta_val > 0.0 and ticker in policy.eligible_tickers:
                raw_buys.append((ticker, delta_val, price, bps))

        # Cash conservation: ensure total buy notional + costs <= starting cash + net sell proceeds
        available_cash = portfolio.cash + sum(
            o.estimated_notional - o.estimated_cost for o in sells
        )
        total_buy_cash_needed = sum(
            dv * (1.0 + bps / 10_000.0) for _, dv, _, bps in raw_buys
        )
        scale = 1.0
        if total_buy_cash_needed > available_cash - 0.01 and total_buy_cash_needed > 0.0:
            scale = max(0.0, (available_cash - 0.05) / total_buy_cash_needed)

        buys: list[TradeOrder] = []
        for ticker, delta_val, price, bps in raw_buys:
            scaled_val = delta_val * scale
            if scaled_val < 1.0:
                continue
            buy_qty = float(round(scaled_val / price, 6))
            if buy_qty <= 1e-9:
                continue
            notional = buy_qty * price
            cost = notional * (bps / 10_000.0)
            oid = f"ORD-{account_id}-P{period:02d}-A{attempt_id}-{ticker}-BUY"
            buys.append(
                TradeOrder(
                    order_id=oid,
                    idempotency_key=f"IDEM-{oid}",
                    account_id=account_id,
                    period=period,
                    ticker=ticker,
                    side=TradeSide.BUY,
                    quantity=buy_qty,
                    reference_price=price,
                    estimated_notional=notional,
                    estimated_cost=cost,
                )
            )

        # Sells always precede buys so freed cash funds purchases sequentially
        return sells + buys

    @staticmethod
    def _construct_safe_start(
        bounds: list[tuple[float, float]],
        eq_mask: np.ndarray,
        max_eq: float,
        esg_vec: np.ndarray,
        min_esg: float,
        cash_idx: int,
    ) -> np.ndarray | None:
        w = np.array([b[0] for b in bounds], dtype=np.float64)
        rem = 1.0 - float(np.sum(w))
        eq_used = float(eq_mask @ w)
        if rem < -1e-7 or eq_used > max_eq + 1e-7:
            return None

        # Priority: CASH_MMF first (lowest vol, highest ESG), then non-equity by ESG desc, then equity by ESG desc
        non_eq = [i for i in range(len(bounds)) if i != cash_idx and eq_mask[i] == 0.0]
        non_eq.sort(key=lambda i: esg_vec[i], reverse=True)
        eq_idxs = [i for i in range(len(bounds)) if eq_mask[i] > 0.0]
        eq_idxs.sort(key=lambda i: esg_vec[i], reverse=True)
        order = [cash_idx] + non_eq + eq_idxs

        for idx in order:
            if rem <= 1e-12:
                break
            room = bounds[idx][1] - w[idx]
            if eq_mask[idx] > 0.0:
                room = min(room, max_eq - eq_used)
            add = min(rem, max(0.0, room))
            if add > 0.0:
                w[idx] += add
                rem -= add
                if eq_mask[idx] > 0.0:
                    eq_used += add

        if abs(float(np.sum(w)) - 1.0) > 1e-6:
            return None
        if min_esg > 0.0 and float(esg_vec @ w) < min_esg - 1e-4:
            return None
        return w
