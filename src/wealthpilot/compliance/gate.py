"""Independent deterministic ComplianceGateAgent with HMAC authorization signing."""

from datetime import datetime, timezone
import hashlib
import hmac
import json
import math
import os
import threading

import numpy as np
from pydantic import BaseModel

from wealthpilot.agents.base import BaseAgent
from wealthpilot.agents.client_profiling import ClientProfilingAgent, ClientProfilingInput
from wealthpilot.compliance.ledger import IdempotencyLedger
from wealthpilot.data.universe import ASSET_BY_TICKER, CASH_TICKER, TICKERS
from wealthpilot.models.client import ClientProfile
from wealthpilot.models.compliance import AuthorizationDecision, TradeComplianceResult
from wealthpilot.models.enums import AssetClass, ComplianceStatus, TradeSide, ViolationCode
from wealthpilot.models.market import MarketAnalytics
from wealthpilot.models.portfolio import PortfolioState, TradeBatchProposal, TradeOrder


class ComplianceGateInput(BaseModel):
    proposal: TradeBatchProposal
    profile: ClientProfile
    portfolio: PortfolioState
    market: MarketAnalytics


def compute_decision_hmac(
    secret: str,
    decision_id: str,
    proposal_id: str,
    account_id: str,
    period: int,
    nonce: str,
    approved_orders: list[TradeOrder],
) -> str:
    """Compute canonical HMAC-SHA256 signature over an authorization payload."""
    canonical = {
        "decision_id": decision_id,
        "proposal_id": proposal_id,
        "account_id": account_id,
        "period": period,
        "nonce": nonce,
        "approved_orders": [
            {
                "order_id": o.order_id,
                "idempotency_key": o.idempotency_key,
                "account_id": o.account_id,
                "period": o.period,
                "ticker": o.ticker,
                "side": o.side.value,
                "quantity": round(o.quantity, 8),
                "reference_price": round(o.reference_price, 8),
            }
            for o in approved_orders
        ],
    }
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hmac.new(secret.encode("utf-8"), encoded, hashlib.sha256).hexdigest()


class ComplianceGateAgent(BaseAgent[ComplianceGateInput, AuthorizationDecision]):
    """Independent deterministic trade authorization gate that optimizers cannot bypass."""

    def __init__(
        self,
        idempotency_ledger: IdempotencyLedger,
        secret: str | None = None,
        secret_env_var: str = "WEALTHPILOT_COMPLIANCE_SECRET",
        weight_tolerance: float = 1e-4,
    ) -> None:
        super().__init__("ComplianceGateAgent")
        self._idempotency_ledger = idempotency_ledger
        self._secret = secret or os.environ.get(
            secret_env_var, "wealthpilot-deterministic-compliance-key-v1"
        )
        self._weight_tolerance = weight_tolerance
        self._profiler = ClientProfilingAgent()
        self._seq_lock = threading.Lock()
        self._seq = 0

    @property
    def verification_secret(self) -> str:
        return self._secret

    def _next_nonce(self) -> str:
        with self._seq_lock:
            self._seq += 1
            return f"NONCE-{self._seq:08d}"

    def _execute(self, payload: ComplianceGateInput) -> AuthorizationDecision:
        proposal = payload.proposal
        profile = payload.profile
        portfolio = payload.portfolio
        market = payload.market

        nonce = self._next_nonce()
        decision_id = f"AUTH-{profile.account_id}-P{market.period:02d}-{nonce}"

        # Independent mandate feasibility check (never trusting upstream policy objects)
        policy = self._profiler.run(ClientProfilingInput(profile=profile))

        results_by_idx: dict[int, TradeComplianceResult] = {}
        candidate_items: list[tuple[int, TradeOrder]] = []
        seen_batch_keys: set[str] = set()
        seen_order_ids: set[str] = set()

        sim_cash = portfolio.cash
        sim_pos = dict(portfolio.positions)

        # Pass 1: per-order schema, idempotency, price, eligibility, holdings, and sequential cash checks
        for idx, order in enumerate(proposal.orders):
            v_codes: list[ViolationCode] = []
            reasons: list[str] = []

            if (
                proposal.account_id != profile.account_id
                or order.account_id != profile.account_id
                or order.account_id != portfolio.account_id
            ):
                v_codes.append(ViolationCode.INVALID_SCHEMA)
                reasons.append(
                    f"Order account_id {order.account_id} mismatches profile {profile.account_id}."
                )
            if proposal.period != market.period or order.period != market.period:
                v_codes.append(ViolationCode.INVALID_SCHEMA)
                reasons.append(f"Order period {order.period} mismatches market period {market.period}.")

            if order.order_id in seen_order_ids:
                v_codes.append(ViolationCode.DUPLICATE_REQUEST)
                reasons.append(f"Duplicate order_id '{order.order_id}' in batch.")
            seen_order_ids.add(order.order_id)

            if order.idempotency_key in seen_batch_keys or self._idempotency_ledger.contains(
                order.idempotency_key
            ):
                v_codes.append(ViolationCode.DUPLICATE_REQUEST)
                reasons.append(f"Duplicate idempotency_key '{order.idempotency_key}'.")
            seen_batch_keys.add(order.idempotency_key)

            asset = ASSET_BY_TICKER.get(order.ticker)
            if asset is None:
                v_codes.append(ViolationCode.UNKNOWN_ASSET)
                reasons.append(f"Ticker '{order.ticker}' is not in the approved asset universe.")

            live_price = market.current_prices.get(order.ticker)
            if (
                live_price is None
                or not math.isfinite(live_price)
                or live_price <= 0.0
                or not math.isfinite(order.reference_price)
                or order.reference_price <= 0.0
                or not math.isfinite(order.quantity)
                or order.quantity <= 0.0
            ):
                v_codes.append(ViolationCode.INVALID_PRICE)
                reasons.append(f"Invalid live price or quantity for '{order.ticker}'.")
            elif abs(order.reference_price - live_price) / live_price > 0.01:
                v_codes.append(ViolationCode.INVALID_PRICE)
                reasons.append(
                    f"Reference price {order.reference_price} diverges >1% from live price {live_price}."
                )

            if not policy.is_feasible and order.side == TradeSide.BUY:
                v_codes.append(ViolationCode.INFEASIBLE_MANDATE)
                reasons.append(
                    "Client mandate is infeasible: " + "; ".join(policy.infeasibility_reasons)
                )

            if asset is not None and live_price is not None and math.isfinite(live_price) and live_price > 0.0:
                notional = order.quantity * live_price
                cost = notional * (asset.transaction_cost_bps / 10_000.0)

                if order.side == TradeSide.SELL:
                    avail_qty = sim_pos.get(order.ticker, 0.0)
                    if order.quantity > avail_qty + 1e-6:
                        v_codes.append(ViolationCode.INSUFFICIENT_HOLDINGS)
                        reasons.append(
                            f"Cannot sell {order.quantity:.6f} of {order.ticker}; held {avail_qty:.6f}."
                        )
                else:
                    if order.ticker in profile.restricted_tickers:
                        v_codes.append(ViolationCode.ASSET_RESTRICTED)
                        reasons.append(f"Ticker '{order.ticker}' is explicitly restricted.")
                    if asset.asset_class in profile.excluded_asset_classes:
                        v_codes.append(ViolationCode.CLASS_EXCLUDED)
                        reasons.append(
                            f"Asset class '{asset.asset_class.value}' is excluded by client mandate."
                        )
                    if asset.risk_tier > profile.max_asset_risk_tier:
                        v_codes.append(ViolationCode.RISK_TIER_EXCEEDED)
                        reasons.append(
                            f"Asset risk tier {asset.risk_tier} exceeds client max {profile.max_asset_risk_tier}."
                        )
                    if notional + cost > sim_cash + 1e-4:
                        v_codes.append(ViolationCode.INSUFFICIENT_CASH)
                        reasons.append(
                            f"Insufficient cash ({sim_cash:.2f}) for BUY notional+cost ({notional + cost:.2f})."
                        )

                if not v_codes:
                    # Tentatively update sequential cash/holdings
                    if order.side == TradeSide.SELL:
                        sim_pos[order.ticker] = max(0.0, sim_pos.get(order.ticker, 0.0) - order.quantity)
                        sim_cash += notional - cost
                    else:
                        sim_pos[order.ticker] = sim_pos.get(order.ticker, 0.0) + order.quantity
                        sim_cash -= notional + cost
                    candidate_items.append((idx, order))

            if v_codes:
                results_by_idx[idx] = TradeComplianceResult(
                    order_id=order.order_id,
                    idempotency_key=order.idempotency_key,
                    ticker=order.ticker,
                    side=order.side,
                    quantity=order.quantity,
                    status=ComplianceStatus.REJECTED,
                    violation_codes=v_codes,
                    reasons=reasons,
                )

        # Pass 2: Iterative post-batch portfolio-level constraint verification & pruning
        cov = np.array(market.covariance_matrix, dtype=np.float64)
        approved_items = list(candidate_items)

        while approved_items:
            approved_orders_view = [o for _, o in approved_items]
            post_cash, post_pos, ok_cash = self._simulate_batch(
                portfolio, approved_orders_view, market.current_prices
            )
            if not ok_cash:
                culprit_item = next(
                    (item for item in reversed(approved_items) if item[1].side == TradeSide.BUY),
                    None,
                )
                if culprit_item is None:
                    break
                approved_items.remove(culprit_item)
                c_idx, culprit = culprit_item
                results_by_idx[c_idx] = TradeComplianceResult(
                    order_id=culprit.order_id,
                    idempotency_key=culprit.idempotency_key,
                    ticker=culprit.ticker,
                    side=culprit.side,
                    quantity=culprit.quantity,
                    status=ComplianceStatus.REJECTED,
                    violation_codes=[ViolationCode.INSUFFICIENT_CASH],
                    reasons=["Order causes negative post-batch settlement cash."],
                )
                continue

            violation = self._check_portfolio_constraints(
                profile=profile,
                policy_feasible=policy.is_feasible,
                cash=post_cash,
                positions=post_pos,
                prices=market.current_prices,
                cov=cov,
                orders=approved_orders_view,
            )
            if violation is None:
                break

            culprit, v_code, reason = violation
            if culprit is None:
                break
            culprit_item = next((item for item in reversed(approved_items) if item[1] is culprit), None)
            if culprit_item is None:
                break
            approved_items.remove(culprit_item)
            c_idx, _ = culprit_item
            results_by_idx[c_idx] = TradeComplianceResult(
                order_id=culprit.order_id,
                idempotency_key=culprit.idempotency_key,
                ticker=culprit.ticker,
                side=culprit.side,
                quantity=culprit.quantity,
                status=ComplianceStatus.REJECTED,
                violation_codes=[v_code],
                reasons=[reason],
            )

        approved_orders = [o for _, o in approved_items]
        for idx, order in approved_items:
            results_by_idx[idx] = TradeComplianceResult(
                order_id=order.order_id,
                idempotency_key=order.idempotency_key,
                ticker=order.ticker,
                side=order.side,
                quantity=order.quantity,
                status=ComplianceStatus.APPROVED,
                violation_codes=[],
                reasons=[],
            )

        all_results = [results_by_idx[idx] for idx in range(len(proposal.orders))]
        rejected_results = [r for r in all_results if r.status == ComplianceStatus.REJECTED]

        signature = compute_decision_hmac(
            secret=self._secret,
            decision_id=decision_id,
            proposal_id=proposal.proposal_id,
            account_id=profile.account_id,
            period=market.period,
            nonce=nonce,
            approved_orders=approved_orders,
        )

        return AuthorizationDecision(
            decision_id=decision_id,
            proposal_id=proposal.proposal_id,
            account_id=profile.account_id,
            period=market.period,
            approved_orders=approved_orders,
            rejected_results=rejected_results,
            all_results=all_results,
            overall_approved=len(rejected_results) == 0,
            issued_at_utc=datetime.now(timezone.utc).isoformat(),
            nonce=nonce,
            signature_hmac=signature,
        )

    @staticmethod
    def _simulate_batch(
        portfolio: PortfolioState,
        orders: list[TradeOrder],
        prices: dict[str, float],
    ) -> tuple[float, dict[str, float], bool]:
        cash = portfolio.cash
        pos = dict(portfolio.positions)
        for order in orders:
            price = prices[order.ticker]
            bps = ASSET_BY_TICKER[order.ticker].transaction_cost_bps
            notional = order.quantity * price
            cost = notional * (bps / 10_000.0)
            if order.side == TradeSide.SELL:
                pos[order.ticker] = max(0.0, pos.get(order.ticker, 0.0) - order.quantity)
                cash += notional - cost
            else:
                if notional + cost > cash + 1e-4:
                    return cash, pos, False
                pos[order.ticker] = pos.get(order.ticker, 0.0) + order.quantity
                cash -= notional + cost
        return max(0.0, cash), pos, True

    def _check_portfolio_constraints(
        self,
        profile: ClientProfile,
        policy_feasible: bool,
        cash: float,
        positions: dict[str, float],
        prices: dict[str, float],
        cov: np.ndarray,
        orders: list[TradeOrder],
    ) -> tuple[TradeOrder | None, ViolationCode, str] | None:
        tol = self._weight_tolerance
        buys = [o for o in orders if o.side == TradeSide.BUY]
        if not buys and not policy_feasible:
            return None

        vals = np.array(
            [
                positions.get(t, 0.0) * prices[t] + (cash if t == CASH_TICKER else 0.0)
                for t in TICKERS
            ],
            dtype=np.float64,
        )
        nav = float(np.sum(vals))
        if nav <= 0.0:
            return None
        w = vals / nav

        # 1. Single-asset concentration limit (non-cash assets)
        for i, ticker in enumerate(TICKERS):
            if ticker == CASH_TICKER:
                continue
            if w[i] > profile.max_single_asset_weight + tol:
                culprit = next((o for o in reversed(buys) if o.ticker == ticker), None)
                if culprit is not None:
                    return (
                        culprit,
                        ViolationCode.CONCENTRATION_BREACH,
                        f"Post-trade weight of {ticker} ({w[i]:.4f}) exceeds limit {profile.max_single_asset_weight:.4f}.",
                    )

        # 2. Minimum cash reserve
        cash_idx = TICKERS.index(CASH_TICKER)
        if w[cash_idx] < profile.min_cash_reserve - tol:
            non_cash_buys = [o for o in buys if o.ticker != CASH_TICKER]
            if non_cash_buys:
                culprit = max(non_cash_buys, key=lambda o: o.estimated_notional)
                return (
                    culprit,
                    ViolationCode.MIN_CASH_BREACH,
                    f"Post-trade cash reserve ({w[cash_idx]:.4f}) below minimum {profile.min_cash_reserve:.4f}.",
                )
            cash_sells = [o for o in orders if o.side == TradeSide.SELL and o.ticker == CASH_TICKER]
            if cash_sells:
                return (
                    cash_sells[-1],
                    ViolationCode.MIN_CASH_BREACH,
                    f"Selling {CASH_TICKER} breaches minimum cash reserve {profile.min_cash_reserve:.4f}.",
                )

        # 3. Equity class cap
        eq_weight = sum(
            w[i] for i, t in enumerate(TICKERS) if ASSET_BY_TICKER[t].asset_class == AssetClass.EQUITY
        )
        if eq_weight > profile.max_equity_weight + tol:
            eq_buys = [
                o for o in buys if ASSET_BY_TICKER[o.ticker].asset_class == AssetClass.EQUITY
            ]
            if eq_buys:
                culprit = max(eq_buys, key=lambda o: o.estimated_notional)
                return (
                    culprit,
                    ViolationCode.EQUITY_CAP_BREACH,
                    f"Post-trade equity weight ({eq_weight:.4f}) exceeds cap {profile.max_equity_weight:.4f}.",
                )

        # 4. ESG floor
        if profile.min_esg_score > 0.0:
            weighted_esg = sum(w[i] * ASSET_BY_TICKER[t].esg_score for i, t in enumerate(TICKERS))
            if weighted_esg < profile.min_esg_score - 0.05:
                low_esg_buys = [
                    o for o in buys if ASSET_BY_TICKER[o.ticker].esg_score < profile.min_esg_score
                ]
                culprit = (
                    min(low_esg_buys, key=lambda o: ASSET_BY_TICKER[o.ticker].esg_score)
                    if low_esg_buys
                    else (buys[-1] if buys else None)
                )
                if culprit is not None:
                    return (
                        culprit,
                        ViolationCode.ESG_FLOOR_BREACH,
                        f"Post-trade ESG score ({weighted_esg:.2f}) below floor {profile.min_esg_score:.2f}.",
                    )

        # 5. Ex-ante volatility cap
        post_vol = float(np.sqrt(max(0.0, float(w @ cov @ w))))
        if post_vol > profile.max_annual_volatility + 1e-4:
            risky_buys = [o for o in buys if o.ticker != CASH_TICKER]
            if risky_buys:
                culprit = max(
                    risky_buys,
                    key=lambda o: ASSET_BY_TICKER[o.ticker].risk_tier * o.estimated_notional,
                )
                return (
                    culprit,
                    ViolationCode.VOLATILITY_CAP_BREACH,
                    f"Post-trade volatility ({post_vol:.4f}) exceeds limit {profile.max_annual_volatility:.4f}.",
                )

        return None
