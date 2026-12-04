# AI Assistance Audit Log

## 1. AI Tools Used
- **Antigravity (Gemini 4 Hydrogen)** — Used for architecture drafting, module implementation, test authoring, debugging, and benchmark script generation. All generated logic was executed, inspected against invariant checks, and verified empirically via automated `pytest` suites and full simulation runs.

---

## 2. Genuine Defects Caught & Corrected During Development

### Case A — Undefined Variable & Silent Exception Masking
- **Original Issue**: `PortfolioOptimizationAgent._execute` contained `float(w_opt @ cov @ w)` referencing an undefined variable `w` instead of `w_opt`. Simultaneously, `SimulationEngine.run` caught generic `Exception` without logging, turning the bug into `processing_failures=1200`.
- **How Identified**: Initial execution of `scripts/run_all.py` reported `1200` processing failures with `0` executed trades; running `pytest tests/unit/test_agents.py` exposed the `NameError` traceback at `portfolio_optimization.py:207`.
- **Technical Impact**: Complete failure of portfolio optimization across all 50 accounts and 24 months.
- **Correction**: Replaced `w` with `w_opt`, supplied analytical Jacobians to `SLSQP` (reducing 50x24 runtime from ~58s to ~21s), and added `logger.exception(...)` in `SimulationEngine`.
- **Verification Test**: `tests/unit/test_agents.py::test_optimizer_and_compliance_end_to_end` and `scripts/run_all.py` (`processing_failures == 0`).

### Case B — Micro-Trade Threshold Causing Residual Concentration & Volatility Breaches
- **Original Issue**: `PortfolioOptimizationAgent._generate_orders` dropped any order with `abs(delta_val) < min_trade_notional` (`$100`) without checking whether the dropped sell funded a buy or repaired a limit drift. On standard accounts this caused 25 post-step concentration/volatility breaches (`0.2617 > 0.2602`); on an unseen `$1,000` account (`EXT-SMALL`), `$100` equaled 10% of AUM, causing 3 volatility breaches.
- **How Identified**: Post-step invariant assertions in `PortfolioMonitoringAgent` flagged 25 invariant violations in `outputs/default_run/account_metrics.csv`, and `tests/adversarial/test_adversarial.py::test_unseen_extreme_client_profiles` failed (`3 == 0`).
- **Technical Impact**: Partial/unbalanced rebalance batches left portfolios slightly above single-asset concentration or volatility limits.
- **Correction**: Added limit-repair bypasses on `min_trade_notional`, scaled effective minimum notional by account NAV (`min(min_trade_notional, max(1.0, 0.002 * nav))`), enforced explicit cash conservation scaling across buy orders, and introduced a `0.002` interior safety margin on non-cash upper bounds.
- **Verification Test**: `tests/adversarial/test_adversarial.py::test_unseen_extreme_client_profiles` and `tests/invariants/test_invariants.py` (`0` compliance breaches across all 1,200 account-months).

### Case C — Non-Reentrant SciPy SLSQP/HiGHS Thread-Pool Hang & `<freed thread state>` Fault
- **Original Issue**: Executing `SimulationEngine` with `concurrency_workers=4` caused hangs inside `SLSQP`/`linprog`, and re-creating a `ThreadPoolExecutor` 24 times per simulation while calling `scipy.optimize.linprog` (`_highs_wrapper`) and `tracemalloc.stop()` triggered a `Windows fatal exception: access violation (<freed thread state>)` on Python 3.14.
- **How Identified**: Observed in `pytest` faulthandler stack traces during `test_full_50_account_24_month_simulation` and `test_all_system_invariants_across_seeds[42]` pointing directly to `_highs_wrapper.py:166`.
- **Technical Impact**: Unreliable multi-threaded execution, test hangs, and slower optimization (~20s vs ~3.8s).
- **Correction**: Added `SCIPY_SOLVER_LOCK`, replaced 1,200 hot-path `linprog` calls with analytical `_construct_safe_start` (keeping `linprog` as fallback only), reused a single `ThreadPoolExecutor` across periods, and replaced `tracemalloc` with `psutil` RSS peak tracking.
- **Verification Test**: Full `python -m pytest` suite (`22/22` tests passing in `18.50s` with zero warnings or access violations).

### Case D — Audit Findings: Duplicate `order_id` Collision, Cross-Account Replay & Rollback Null-Price Guard
- **Original Issue**: During final independent audit, inspection showed `ComplianceGateAgent` keyed results by `order.order_id` (allowing duplicate `order_id`s in one batch to overwrite results), `abs(nan - live)/live > 0.01` evaluated `False` for `NaN` `reference_price`, `TradeExecutionAgent` did not check `decision.account_id == profile.account_id` or `decision.period == snap.period`, and rollback audit logging called `max(0.0, price)` without guarding `None`.
- **How Identified**: Manual line-by-line security and edge-case audit of `gate.py` and `executor.py`.
- **Technical Impact**: Potential audit-record loss or `TypeError` on malformed adversarial inputs.
- **Correction**: Indexed compliance results by position and rejected duplicate `order_id`s, added finite-price checks, enforced cross-account/period checks in `TradeExecutionAgent`, and added `_safe_price(...)`.
- **Verification Test**: `test_duplicate_order_id_and_cross_account_decision_rejected` and `test_rollback_with_missing_ticker_price_in_snapshot` in `tests/adversarial/test_adversarial.py`.
