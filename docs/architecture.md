# WealthPilot AI — System Architecture & Design Decisions

> **Problem Statement (Official Yubi Problem 5):** Engineer multi-agent systems to execute continuous asset management across 50 distinct client accounts over a simulated two-year horizon with zero compliance breaches or unsuitable trades.

This document distinguishes **Official Requirements** (from the Yubi Engineering Campus Challenge Problem 5 specification) from **Design Decisions & Assumptions** introduced by the engineering team.

---

## 1. Requirements Classification

### 1.1 Official Requirements
- Manage **50 distinct client accounts** continuously over **24 simulated months** (2 years).
- Multi-agent architecture with meaningful, testable responsibilities.
- Client-specific investment suitability, risk-aware allocation, and independent compliance verification.
- Safe trade execution that independently verifies authorization and prevents bypassing the compliance gate.
- **Zero compliance breaches** and **zero unsuitable executed trades** as hard system invariants.
- Reproducible simulation driven by configurable random seeds.
- Auditable record of all proposed, approved, rejected, and executed trades.
- Automated unit, integration, boundary, adversarial, and invariant tests.
- Empirical performance benchmarking and one-command end-to-end execution within 3 minutes.

### 1.2 Engineering Design Assumptions
- **Execution cadence**: Monthly discrete rebalancing evaluation ($t = 0, 1, \dots, 23$, representing 24 simulated months), with an initial 12-month historical warm-up window ($t = -12 \dots -1$) for sample covariance estimation.
- **Asset universe**: 12 liquid multi-asset ETFs/instruments spanning Equities, Fixed Income, Real Assets, Commodities, and Cash/Money Market.
- **Fractional shares**: Portfolios support fractional share quantities (to 6 decimal places) so small accounts (\$50k) and large accounts (\$5M) can both achieve precise weight targets without rounding-induced concentration breaches.
- **Long-only, unlevered**: Short selling and margin borrowing are disabled ($w_i \ge 0$, $\sum w_i = 1$).
- **No tax-loss harvesting**: Accounts are modeled pre-tax; transaction costs are modeled explicitly via tier-based spread + commission basis points.

---

## 2. Multi-Agent System Architecture

Each agent inherits from `BaseAgent[InputT, OutputT]`, exposes a strict `Pydantic v2` input/output schema, tracks execution latency, and fails explicitly without silently mutating portfolio state.

```
                     +------------------------+
                     |  MarketSnapshot (t)    |
                     +-----------+------------+
                                 |
                                 v
                     +------------------------+
                     | 1. MarketAnalysisAgent | ---> MarketAnalytics
                     +-----------+------------+
                                 |
    +----------------------------+----------------------------+
    |                            |                            |
    v                            v                            v
+-------------------------+  +-------------------------+  +----------------------+
| 2. ClientProfilingAgent |  | 3. PortfolioOptAgent    |  | 4. RiskEvalAgent     |
|  - Suitability rules    |->|  - Constrained MVO      |->|  - Ex-ante vol, VaR  |
|  - Feasibility check    |  |  - Rebalance deadband   |  |  - Stress & drawdown |
+-------------------------+  +------------+------------+  +----------+-----------+
                                          |                          |
                                          +------------+-------------+
                                                       |
                                                       v
                                      +----------------------------------+
                                      | 5. ComplianceGateAgent           |
                                      | (Independent Deterministic Gate) |
                                      |  - Verifies raw client mandate   |
                                      |  - Issues HMAC-signed auth token |
                                      |  - Logs approved/rejected trades |
                                      +----------------+-----------------+
                                                       |
                                                       v
                                      +----------------------------------+
                                      | 6. TradeExecutionAgent           |
                                      |  - Verifies auth signature       |
                                      |  - Idempotency & account lock    |
                                      |  - Atomic batch state transition |
                                      +----------------+-----------------+
                                                       |
                                                       v
                                      +----------------------------------+
                                      | 7. PortfolioMonitoringAgent      |
                                      |  - NAV, drawdown, Sharpe, drift  |
                                      |  - Post-step invariant checks    |
                                      +----------------------------------+
```

### 2.1 Agent Responsibilities & Failure Modes

| Agent | Input Schema | Output Schema | Failure Handling |
| :--- | :--- | :--- | :--- |
| `MarketAnalysisAgent` | `MarketHistoryWindow` | `MarketAnalytics` | Rejects missing/NaN/non-positive prices; raises `MarketDataError` for corrupt feeds so downstream trading halts safely for that cycle. |
| `ClientProfilingAgent` | `ClientProfile`, `AssetUniverse` | `ClientSuitabilityPolicy` | Detects conflicting or mathematically infeasible mandates (e.g., `min_cash > max_cash`, `sum(max_weights) < 1.0`, zero eligible assets) and flags `is_feasible=False`. |
| `PortfolioOptimizationAgent` | `ClientSuitabilityPolicy`, `MarketAnalytics`, `PortfolioState` | `TradeBatchProposal` | Falls back from SLSQP MVO to minimum-variance defensive allocation if risk ceiling cannot be met; proposes zero trades if policy is infeasible or drift is below deadband. |
| `RiskEvaluationAgent` | `TradeBatchProposal`, `PortfolioState`, `MarketAnalytics`, `ClientProfile` | `RiskAssessment` | Computes post-trade vol, 95% VaR/CVaR, stress loss, and HHI. Issues `VETO` if post-trade vol or drawdown risk breaches mandate. |
| `ComplianceGateAgent` | `TradeBatchProposal`, `ClientProfile`, `PortfolioState`, `MarketSnapshot` | `AuthorizationDecision` | **Never trusts optimizer output.** Re-evaluates all 7 compliance checks sequentially against authoritative `ClientProfile`; rejects offending trades with structured `ViolationCode`s; signs valid approvals with an HMAC-SHA256 token. |
| `TradeExecutionAgent` | `AuthorizationDecision`, `MarketSnapshot` | `ExecutionReport` | Verifies HMAC signature & idempotency ledger; acquires per-account `RLock`; applies copy-on-write atomic batch commit with automatic rollback on any invariant or balance error. |
| `PortfolioMonitoringAgent` | `PortfolioState`, `MarketSnapshot`, `ClientProfile` | `AccountSnapshotMetrics` | Updates NAV, high-water mark, drawdown, realized return, and runs post-step invariant assertions. |

---

## 3. Mandatory System Invariants

The system enforces and automatically verifies 12 invariants (the 10 required invariants plus 2 design invariants):

1. **Suitability Compliance**: No executed trade violates the client's asset-class exclusions, ticker restrictions, risk-tier cap, or ESG mandate.
2. **Portfolio Constraints**: Post-trade holdings never exceed single-asset concentration limits, equity class caps, or fall below minimum cash reserves.
3. **Account Isolation**: Trades and cash movements on account $A$ never modify state, positions, or cash of account $B$.
4. **Idempotency**: Duplicate trade batch or order `idempotency_key` submissions never result in duplicate execution.
5. **Authorization Enforcement**: Execution without a valid, untampered `ComplianceGateAgent` HMAC authorization token is always rejected.
6. **Allocation Mathematics**: Portfolio weights are non-negative ($w_i \ge 0$), finite, and sum to $1.0$ within floating-point tolerance ($10^{-6}$).
7. **Complete Coverage**: All 50 accounts are processed across all 24 simulated months (unless explicitly halted by corrupt data, which is tracked explicitly).
8. **Determinism / Reproducibility**: Identical config + random seed yields bit-identical final NAVs, positions, and audit logs.
9. **Atomicity / No Partial State**: Any failure mid-batch rolls back the account's cash and positions to the exact pre-batch snapshot.
10. **Traceable Audit Evidence**: Every proposed, approved, rejected, and executed trade has an immutable timestamped `AuditRecord` linking proposal ID, compliance decision, and execution status.
11. **Non-Negative Cash & Holdings** (Design Invariant): Cash balance and share quantities are strictly $\ge 0$ at all times.
12. **Zero Compliance Breaches** (Non-Negotiable Invariant): `compliance_breaches == 0` across all executed trades and all post-trade states.

---

## 4. Concurrency & Isolation Design

Although deterministic simulation runs sequentially or in a thread pool over the 50 accounts, `AccountStore` protects every account with an individual `threading.RLock`, and `IdempotencyLedger` uses a thread-safe lock-protected set of processed keys. Concurrent trade submissions against the same account are serialized cleanly, while distinct accounts proceed in parallel without lock contention.
