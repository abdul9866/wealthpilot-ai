"""Thread-safe AccountStore and atomic HMAC-verified TradeExecutionAgent."""

import hmac
import math
import threading

from pydantic import BaseModel

from wealthpilot.agents.base import BaseAgent
from wealthpilot.compliance.gate import compute_decision_hmac
from wealthpilot.compliance.ledger import AuditLedger, IdempotencyLedger
from wealthpilot.data.universe import ASSET_BY_TICKER
from wealthpilot.models.client import ClientProfile
from wealthpilot.models.compliance import (
    AuditRecord,
    AuthorizationDecision,
    ExecutionReport,
)
from wealthpilot.models.enums import (
    ComplianceStatus,
    ExecutionStatus,
    TradeSide,
    ViolationCode,
)
from wealthpilot.models.market import MarketSnapshot
from wealthpilot.models.portfolio import PortfolioState


class AccountStore:
    """Thread-safe isolated portfolio state container with per-account locks."""

    def __init__(self) -> None:
        self._global_lock = threading.Lock()
        self._accounts: dict[str, PortfolioState] = {}
        self._locks: dict[str, threading.RLock] = {}

    def register_account(self, state: PortfolioState) -> None:
        with self._global_lock:
            if state.account_id in self._accounts:
                raise ValueError(f"Account '{state.account_id}' is already registered.")
            self._accounts[state.account_id] = state.model_copy(deep=True)
            self._locks[state.account_id] = threading.RLock()

    def lock_for(self, account_id: str) -> threading.RLock:
        with self._global_lock:
            if account_id not in self._locks:
                raise KeyError(f"Unknown account_id '{account_id}'.")
            return self._locks[account_id]

    def get_snapshot(self, account_id: str) -> PortfolioState:
        lock = self.lock_for(account_id)
        with lock:
            return self._accounts[account_id].model_copy(deep=True)

    def update_state(self, state: PortfolioState) -> None:
        lock = self.lock_for(state.account_id)
        with lock:
            self._accounts[state.account_id] = state.model_copy(deep=True)

    def all_account_ids(self) -> list[str]:
        with self._global_lock:
            return sorted(self._accounts.keys())


class TradeExecutionInput(BaseModel):
    decision: AuthorizationDecision
    market_snapshot: MarketSnapshot
    profile: ClientProfile


class TradeExecutionAgent(BaseAgent[TradeExecutionInput, ExecutionReport]):
    """Executes only cryptographically verified compliance authorizations atomically."""

    def __init__(
        self,
        account_store: AccountStore,
        idempotency_ledger: IdempotencyLedger,
        audit_ledger: AuditLedger,
        verification_secret: str,
    ) -> None:
        super().__init__("TradeExecutionAgent")
        self._store = account_store
        self._idempotency = idempotency_ledger
        self._audit = audit_ledger
        self._secret = verification_secret
        self._decision_lock = threading.Lock()
        self._executed_decision_ids: set[str] = set()
        self._audit_seq = 0

    def _next_audit_id(self) -> str:
        with self._decision_lock:
            self._audit_seq += 1
            return f"AUD-{self._audit_seq:09d}"

    @staticmethod
    def _safe_price(prices: dict[str, float], ticker: str) -> float:
        val = prices.get(ticker)
        if isinstance(val, (int, float)) and math.isfinite(val) and val > 0.0:
            return float(val)
        return 0.0

    def _execute(self, payload: TradeExecutionInput) -> ExecutionReport:
        decision = payload.decision
        snap = payload.market_snapshot
        profile = payload.profile
        account_id = decision.account_id

        if decision.account_id != profile.account_id or decision.period != snap.period:
            self._record_rejected_decision(
                decision,
                snap,
                ExecutionStatus.REJECTED,
                f"Account/period mismatch: decision=({decision.account_id},{decision.period}) vs context=({profile.account_id},{snap.period}).",
            )
            return ExecutionReport(
                decision_id=decision.decision_id,
                account_id=account_id,
                period=snap.period,
                status=ExecutionStatus.REJECTED,
                rejected_order_ids=[o.order_id for o in decision.approved_orders],
                ending_cash=0.0,
                ending_nav=0.0,
                failure_reason="INVALID_AUTHORIZATION: Decision account or period mismatch.",
            )

        lock = self._store.lock_for(account_id)
        with lock:
            current_state = self._store.get_snapshot(account_id)
            nav_before = current_state.market_value(snap.prices)

            # 1. Independently verify HMAC authorization signature (anti-bypass control)
            expected_hmac = compute_decision_hmac(
                secret=self._secret,
                decision_id=decision.decision_id,
                proposal_id=decision.proposal_id,
                account_id=decision.account_id,
                period=decision.period,
                nonce=decision.nonce,
                approved_orders=decision.approved_orders,
            )
            if not hmac.compare_digest(expected_hmac, decision.signature_hmac):
                self._record_rejected_decision(
                    decision, snap, ExecutionStatus.REJECTED, "Invalid HMAC authorization signature."
                )
                return ExecutionReport(
                    decision_id=decision.decision_id,
                    account_id=account_id,
                    period=snap.period,
                    status=ExecutionStatus.REJECTED,
                    rejected_order_ids=[o.order_id for o in decision.approved_orders],
                    ending_cash=current_state.cash,
                    ending_nav=nav_before,
                    failure_reason="INVALID_AUTHORIZATION: HMAC verification failed.",
                )

            # 2. Prevent decision replay
            with self._decision_lock:
                if decision.decision_id in self._executed_decision_ids:
                    return ExecutionReport(
                        decision_id=decision.decision_id,
                        account_id=account_id,
                        period=snap.period,
                        status=ExecutionStatus.REJECTED,
                        rejected_order_ids=[o.order_id for o in decision.approved_orders],
                        ending_cash=current_state.cash,
                        ending_nav=nav_before,
                        failure_reason=f"Duplicate decision replay: {decision.decision_id}.",
                    )

            # Record any orders rejected by ComplianceGateAgent
            now_iso = AuditLedger.utc_now_iso()
            for res in decision.all_results:
                if res.status == ComplianceStatus.REJECTED:
                    price = self._safe_price(snap.prices, res.ticker)
                    self._audit.append(
                        AuditRecord(
                            record_id=self._next_audit_id(),
                            timestamp_utc=now_iso,
                            account_id=account_id,
                            period=snap.period,
                            proposal_id=decision.proposal_id,
                            decision_id=decision.decision_id,
                            order_id=res.order_id,
                            idempotency_key=res.idempotency_key,
                            ticker=res.ticker,
                            side=res.side,
                            quantity=res.quantity,
                            reference_price=price,
                            estimated_notional=res.quantity * max(0.0, price),
                            compliance_status=ComplianceStatus.REJECTED,
                            violation_codes=res.violation_codes,
                            compliance_reasons=res.reasons,
                            execution_status=ExecutionStatus.REJECTED,
                            transaction_cost=0.0,
                        )
                    )

            if not decision.approved_orders:
                with self._decision_lock:
                    self._executed_decision_ids.add(decision.decision_id)
                status = (
                    ExecutionStatus.REJECTED
                    if decision.rejected_results
                    else ExecutionStatus.NO_OP
                )
                return ExecutionReport(
                    decision_id=decision.decision_id,
                    account_id=account_id,
                    period=snap.period,
                    status=status,
                    rejected_order_ids=[r.order_id for r in decision.rejected_results],
                    ending_cash=current_state.cash,
                    ending_nav=nav_before,
                )

            # 3. Copy-on-write atomic staging (rolls back automatically if any check fails)
            staged = current_state.model_copy(deep=True)
            total_notional = 0.0
            total_cost = 0.0
            executed_ids: list[str] = []
            staged_audit: list[AuditRecord] = []

            try:
                for order in decision.approved_orders:
                    if order.account_id != account_id:
                        raise ValueError(f"Cross-account order mismatch: {order.account_id}")

                    asset = ASSET_BY_TICKER.get(order.ticker)
                    if asset is None:
                        raise ValueError(f"Unknown asset {order.ticker}")

                    price = snap.prices.get(order.ticker)
                    if price is None or not math.isfinite(price) or price <= 0.0:
                        raise ValueError(f"Invalid execution price for {order.ticker}: {price!r}")

                    if not math.isfinite(order.quantity) or order.quantity <= 0.0:
                        raise ValueError(f"Invalid quantity for {order.ticker}: {order.quantity!r}")

                    # Independent executor-level sanity check against explicit restrictions
                    if order.side == TradeSide.BUY:
                        if order.ticker in profile.restricted_tickers:
                            raise ValueError(f"Restricted ticker {order.ticker} blocked at execution")
                        if asset.asset_class in profile.excluded_asset_classes:
                            raise ValueError(f"Excluded class {asset.asset_class} blocked at execution")
                        if asset.risk_tier > profile.max_asset_risk_tier:
                            raise ValueError(f"Risk tier {asset.risk_tier} blocked at execution")

                    notional = order.quantity * price
                    cost = notional * (asset.transaction_cost_bps / 10_000.0)

                    if order.side == TradeSide.SELL:
                        held = staged.positions.get(order.ticker, 0.0)
                        if order.quantity > held + 1e-6:
                            raise ValueError(
                                f"Insufficient holdings for {order.ticker}: need {order.quantity}, held {held}"
                            )
                        sell_qty = min(held, order.quantity)
                        avg_cost = staged.cost_basis.get(order.ticker, price)
                        staged.realized_pnl += (price - avg_cost) * sell_qty - cost
                        remaining = held - sell_qty
                        if remaining <= 1e-9:
                            staged.positions.pop(order.ticker, None)
                            staged.cost_basis.pop(order.ticker, None)
                        else:
                            staged.positions[order.ticker] = remaining
                        staged.cash += notional - cost
                    else:
                        if notional + cost > staged.cash + 1e-4:
                            raise ValueError(
                                f"Insufficient cash for {order.ticker}: cash={staged.cash:.2f}, need={notional + cost:.2f}"
                            )
                        staged.cash = max(0.0, staged.cash - (notional + cost))
                        prev_qty = staged.positions.get(order.ticker, 0.0)
                        prev_basis = staged.cost_basis.get(order.ticker, price)
                        new_qty = prev_qty + order.quantity
                        staged.cost_basis[order.ticker] = (
                            (prev_qty * prev_basis) + (order.quantity * price)
                        ) / new_qty
                        staged.positions[order.ticker] = new_qty

                    staged.cumulative_transaction_costs += cost
                    total_notional += notional
                    total_cost += cost
                    executed_ids.append(order.order_id)

                    staged_audit.append(
                        AuditRecord(
                            record_id=self._next_audit_id(),
                            timestamp_utc=now_iso,
                            account_id=account_id,
                            period=snap.period,
                            proposal_id=decision.proposal_id,
                            decision_id=decision.decision_id,
                            order_id=order.order_id,
                            idempotency_key=order.idempotency_key,
                            ticker=order.ticker,
                            side=order.side,
                            quantity=order.quantity,
                            reference_price=price,
                            estimated_notional=notional,
                            compliance_status=ComplianceStatus.APPROVED,
                            violation_codes=[],
                            compliance_reasons=[],
                            execution_status=ExecutionStatus.EXECUTED,
                            transaction_cost=cost,
                        )
                    )

                # Atomically claim all idempotency keys before committing staged state
                keys = [o.idempotency_key for o in decision.approved_orders]
                ok_keys, duplicates = self._idempotency.claim_batch(keys)
                if not ok_keys:
                    raise ValueError(f"Duplicate idempotency keys detected: {duplicates}")

            except Exception as exc:
                # Rollback: staged copy discarded; original state untouched
                for order in decision.approved_orders:
                    price = self._safe_price(snap.prices, order.ticker)
                    self._audit.append(
                        AuditRecord(
                            record_id=self._next_audit_id(),
                            timestamp_utc=now_iso,
                            account_id=account_id,
                            period=snap.period,
                            proposal_id=decision.proposal_id,
                            decision_id=decision.decision_id,
                            order_id=order.order_id,
                            idempotency_key=order.idempotency_key,
                            ticker=order.ticker,
                            side=order.side,
                            quantity=order.quantity,
                            reference_price=price,
                            estimated_notional=order.quantity * price,
                            compliance_status=ComplianceStatus.APPROVED,
                            violation_codes=[ViolationCode.EXECUTION_FAILURE],
                            compliance_reasons=[str(exc)],
                            execution_status=ExecutionStatus.ROLLED_BACK,
                            transaction_cost=0.0,
                        )
                    )
                return ExecutionReport(
                    decision_id=decision.decision_id,
                    account_id=account_id,
                    period=snap.period,
                    status=ExecutionStatus.ROLLED_BACK,
                    rejected_order_ids=[o.order_id for o in decision.approved_orders],
                    ending_cash=current_state.cash,
                    ending_nav=nav_before,
                    failure_reason=str(exc),
                )

            # Atomic commit
            self._store.update_state(staged)
            with self._decision_lock:
                self._executed_decision_ids.add(decision.decision_id)
            self._audit.extend(staged_audit)

            return ExecutionReport(
                decision_id=decision.decision_id,
                account_id=account_id,
                period=snap.period,
                status=ExecutionStatus.EXECUTED,
                executed_order_ids=executed_ids,
                rejected_order_ids=[r.order_id for r in decision.rejected_results],
                total_notional_traded=total_notional,
                total_transaction_cost=total_cost,
                ending_cash=staged.cash,
                ending_nav=staged.market_value(snap.prices),
            )

    def _record_rejected_decision(
        self,
        decision: AuthorizationDecision,
        snap: MarketSnapshot,
        status: ExecutionStatus,
        reason: str,
    ) -> None:
        now_iso = AuditLedger.utc_now_iso()
        for order in decision.approved_orders:
            price = self._safe_price(snap.prices, order.ticker)
            self._audit.append(
                AuditRecord(
                    record_id=self._next_audit_id(),
                    timestamp_utc=now_iso,
                    account_id=decision.account_id,
                    period=snap.period,
                    proposal_id=decision.proposal_id,
                    decision_id=decision.decision_id,
                    order_id=order.order_id,
                    idempotency_key=order.idempotency_key,
                    ticker=order.ticker,
                    side=order.side,
                    quantity=order.quantity,
                    reference_price=price,
                    estimated_notional=order.quantity * price,
                    compliance_status=ComplianceStatus.REJECTED,
                    violation_codes=[ViolationCode.INVALID_AUTHORIZATION],
                    compliance_reasons=[reason],
                    execution_status=status,
                    transaction_cost=0.0,
                )
            )
