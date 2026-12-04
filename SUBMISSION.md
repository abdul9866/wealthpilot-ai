# Yubi Engineering Campus Challenge — Submission

- **Problem Number & Title**: Problem 5 – Autonomous Portfolio Management System
- **Candidate Full Name**: `[CANDIDATE FULL NAME]`
- **Institution & College Roll Identifier**: `[INSTITUTION NAME / ROLL IDENTIFIER]`
- **GitHub Repository Link**: https://github.com/abdul9866/wealthpilot-ai
- **Exact Target Commit Hash**: `[EXACT TARGET COMMIT HASH]`

---

## 1. Problem Definition
Problem 5 requires engineering a multi-agent portfolio management system capable of continuously managing **50 distinct client accounts** over a **24-month simulated horizon** (`1,200` account-months) with **zero compliance breaches** and **zero unsuitable executed trades**. Every investment decision must reflect client-specific risk tolerances, exclusions, and concentration mandates, pass through an independent non-bypassable compliance gate, execute atomically with full auditability, and remain reproducible under configurable random seeds.

## 2. Solution Approach with Use Case
**WealthPilot AI** models an institutional wealth-management workflow across 50 synthetic client mandates spanning five risk tiers (`CONSERVATIVE` to `AGGRESSIVE`), AUMs from \$50k to \$5M, asset-class exclusions, ESG floors, and volatility ceilings. Over 24 months of 3-state Markov regime-switching market returns (`BULL`, `NORMAL`, `STRESS`), each account is evaluated monthly through seven typed agents. In a representative use case, a `MODERATE_CONSERVATIVE` client with high-yield exclusions and a 72.0 ESG floor has drift above threshold during a `STRESS` transition; the optimizer reduces equity exposure into sovereign bonds and cash, risk evaluation verifies VaR/drawdown, and the compliance gate authorizes only mandate-compliant trades.

## 3. User Interface Design
The system exposes a Typer + Rich CLI (`wealthpilot` / `scripts/run_all.py`) that renders live execution summaries and exports structured CSV/JSON audit artifacts (`simulation_summary.json`, `account_metrics.csv`, `audit_ledger.csv`, `final_portfolios.csv`) rather than a web dashboard, prioritizing automated reproducibility and headless evaluation.

## 4. System Architecture & Technical Approach
Seven `Pydantic v2`-typed agents inherit from `BaseAgent`:
1. `MarketAnalysisAgent`: Validates price feeds (rejecting missing/NaN/non-positive prices), flags >3σ shocks, and computes James–Stein shrinkage expected returns and shrinkage SPD covariance matrices.
2. `ClientProfilingAgent`: Maps mandates to bounds and uses `scipy.optimize.linprog` to prove constraint feasibility before optimization.
3. `PortfolioOptimizationAgent`: Solves analytical-gradient constrained Mean-Variance Optimization (`SLSQP`) with minimum-variance/cash defensive fallback and cash-conserving order sizing.
4. `RiskEvaluationAgent`: Computes ex-ante volatility, 95% parametric VaR/ES, -15% equity stress loss, HHI, and drawdown triggers (`APPROVE` / `SCALE_DOWN` / `VETO`).
5. `ComplianceGateAgent`: Independent deterministic gate operating directly on raw `ClientProfile` rules; rejects invalid/unsuitable/over-concentrated orders with structured `ViolationCode`s and seals approvals using **HMAC-SHA256**.
6. `TradeExecutionAgent`: Independently verifies the HMAC signature, enforces `IdempotencyLedger` uniqueness, acquires per-account `RLock`s, and commits via copy-on-write rollback.
7. `PortfolioMonitoringAgent`: Computes NAV, drawdown, Sharpe ratio, and verifies post-step invariants on every account-month.

## 5. Invariants, Concurrency & Edge Conditions
Twelve invariants are enforced and verified automatically (`tests/invariants/`, `tests/adversarial/`): suitability compliance, concentration/equity/ESG/cash/volatility caps, account isolation via per-account `RLock`, idempotency against 16-thread duplicate submission races, anti-bypass HMAC verification, unit-sum weights, full 50x24 coverage, seed determinism, atomic rollback on mid-batch price failure, full `AuditRecord` traceability, non-negative cash/holdings, and zero compliance breaches. Conflicting client mandates (`INFEASIBLE_MANDATE`), -40% equity crashes, corrupt/NaN feeds (`MarketDataError`), and invalid configurations fail safely without executing unsuitable trades.

## 6. Empirical Benchmarks & Performance Metrics
Evaluated on Python 3.14.6, Windows 11 (16 logical CPUs), `seed=42`:
- **One-Command 50×24 Run (`scripts/run_all.py`)**: `3.749s` runtime, `320.11` acct-mo/s, `p50=2.73ms` / `p95=4.77ms` / `p99=5.10ms`, `152.47 MB` peak RSS memory, `6,220` proposed / `6,220` executed trades, `0` compliance breaches, `0` unsuitable trades, `0` invariant failures.
- **Multi-Seed & Scaling (`benchmarks/run_benchmarks.py`)**:
  - `50×24` sequential (`seed=42`): `3.769s`, `318.38` acct-mo/s, `p50=2.73ms`, `0` breaches.
  - `50×24` 4-worker threads (`seed=42`): `4.344s`, `276.25` acct-mo/s, `p50=11.13ms`, `0` breaches.
  - `50×24` stress seeds (`101`, `2026`): `3.580s` / `4.050s`, `0` breaches.
  - Scaling (`10`, `25`, `100` accounts × 24 months): `0.743s`, `1.857s`, `7.403s` (linear $O(N)$ scaling, `0` breaches).
- **Automated Tests**: `22/22` passed (`python -m pytest`, `18.50s`). Simulated metrics do not imply real-world profitability.

## 7. Trade-Off Analysis & Scalability Limits
- **Sequential vs. Thread-Pool Execution**: SciPy's legacy Fortran `SLSQP` and HiGHS `linprog` solvers are non-reentrant and guarded by `SCIPY_SOLVER_LOCK`; combined with Python's GIL, 4 worker threads incur `4×` higher per-account latency (`11.13ms` vs `2.73ms`) than sequential execution (`workers=1`). Scaling beyond ~500 accounts would benefit from `ProcessPoolExecutor` sharding by account.
- **In-Memory Store vs. Persistent DB**: Copy-on-write `AccountStore` ensures fast deterministic rollbacks, though multi-node deployment would require transactional SQL/event-sourced persistence.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools Used**: Antigravity (Gemini 4 Hydrogen) for scaffolding, agent implementation, test generation, and debugging.
- **Genuine Bugs Identified & Fixed**:
  1. `PortfolioOptimizationAgent` initially referenced undefined `w` instead of `w_opt` (`NameError`), masked by generic exception catching (`1,200` failures); caught via `pytest`, fixed to `w_opt` with explicit exception logging and analytical Jacobians.
  2. Skipping `<$100` micro-sells caused cash shortfalls and 25 minor concentration/volatility drifts (and 3 breaches on an unseen `$1,000` account); fixed via limit-repair bypasses, NAV-scaled thresholds, and cash-conservation scaling.
  3. Concurrent `ThreadPoolExecutor` runs hit `HiGHS`/`SLSQP` and `<freed thread state>` faults on Windows Python 3.14; resolved via analytical safe-start construction, `SCIPY_SOLVER_LOCK`, and reused thread pools.
