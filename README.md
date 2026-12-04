# WealthPilot AI

**Yubi Engineering Campus Challenge — Problem 5: Autonomous Portfolio Management System**

WealthPilot AI is a multi-agent portfolio management system that executes continuous asset allocation, risk evaluation, independent deterministic compliance authorization, atomic trade execution, and invariant monitoring across **50 distinct client accounts** over a **24-month simulated horizon** with **zero compliance breaches** and **zero unsuitable executed trades**.

---

## 1. Problem Definition

- **Official Problem Statement**: Engineer multi-agent systems to execute continuous asset management across 50 distinct client accounts over a simulated two-year horizon with zero compliance breaches or unsuitable trades.
- **Core Requirements**:
  - Manage 50 distinct client mandates across 24 simulated monthly periods (`1,200` account-months).
  - Decouple portfolio optimization from an independent, deterministic, non-bypassable compliance authorization gate.
  - Enforce hard system invariants: suitability, portfolio constraints, account isolation, idempotency, atomic execution (no partial state), reproducibility via configurable seed, and complete trade auditability.
  - Validate behavior against normal, boundary, and adversarial conditions.

---

## 2. Architecture & Execution Flow

WealthPilot AI coordinates seven specialized, schema-typed (`Pydantic v2`) agents:

1. **`MarketAnalysisAgent`** (`src/wealthpilot/agents/market_analysis.py`): Validates rolling price snapshots (rejecting missing/NaN/non-positive prices), flags extreme shocks, and computes shrinkage expected returns and positive-definite covariance matrices.
2. **`ClientProfilingAgent`** (`src/wealthpilot/agents/client_profiling.py`): Translates each `ClientProfile` into a `ClientSuitabilityPolicy` and runs linear programming feasibility checks to detect contradictory mandates before optimization.
3. **`PortfolioOptimizationAgent`** (`src/wealthpilot/agents/portfolio_optimization.py`): Solves constrained Mean-Variance Optimization (`SLSQP` with analytical Jacobians and minimum-variance/cash defensive fallback), applies drift-threshold rebalancing, and enforces cash conservation across sells and buys.
4. **`RiskEvaluationAgent`** (`src/wealthpilot/agents/risk_evaluation.py`): Evaluates pre/post-trade annualized volatility, 95% parametric VaR and Expected Shortfall, -15% equity stress loss, HHI concentration, and drawdown limits (`APPROVE` / `SCALE_DOWN` / `VETO`).
5. **`ComplianceGateAgent`** (`src/wealthpilot/compliance/gate.py`): Independent deterministic gate that never trusts upstream optimizer policies. Re-validates every trade against raw `ClientProfile` mandates (exclusions, restricted tickers, risk tiers, idempotency, cash, concentration, equity cap, ESG floor, volatility cap), prunes offending orders with `ViolationCode`s, and seals approvals with an **HMAC-SHA256** token.
6. **`TradeExecutionAgent`** (`src/wealthpilot/execution/executor.py`): Independently verifies the HMAC-SHA256 signature and `IdempotencyLedger`, acquires per-account `RLock`s in `AccountStore`, stages trades via copy-on-write with automatic rollback on failure, and writes immutable `AuditRecord`s.
7. **`PortfolioMonitoringAgent`** (`src/wealthpilot/agents/monitoring.py`): Updates NAV, high-water mark, drawdown, realized volatility, and Sharpe ratio, and executes post-step invariant assertions on every account-month.

Further design details are documented in [docs/architecture.md](docs/architecture.md), [docs/financial_model.md](docs/financial_model.md), and [docs/ai_audit_log.md](docs/ai_audit_log.md).

---

## 3. Technology Choices

- **Python 3.14**: Expressive numerical ecosystem and strict type tooling.
- **Pydantic v2 (`2.13.5`)**: Strict runtime schema validation for every agent boundary and configuration file.
- **NumPy (`2.5.2`) & SciPy (`1.18.1`)**: Cholesky-based regime-switching return generation, LP feasibility proving (`linprog`), and analytical-gradient constrained MVO (`SLSQP`).
- **Pandas (`3.0.5`) & PyYAML (`6.0.3`)**: Structured CSV artifact export and reproducible YAML configuration.
- **pytest (`9.1.1`)**: Automated unit, integration, adversarial, and invariant verification.

---

## 4. Setup Instructions

### Local Python Environment
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install --no-cache-dir -r requirements.txt
pip install --no-cache-dir --no-deps -e .
```

### Docker
```bash
docker build -t wealthpilot-ai:1.0.0 .
docker run --rm wealthpilot-ai:1.0.0
```
*(Note: The `Dockerfile` uses `python:3.14-slim` and pinned dependencies from `requirements.txt`.)*

---

## 5. Environment Configuration

Simulation parameters are configured in `configs/default_simulation.yaml`:
- `simulation.num_accounts`: `50`
- `simulation.horizon_months`: `24`
- `simulation.warmup_months`: `12`
- `simulation.seed`: `42`
- `simulation.concurrency_workers`: `1` (set `>1` for multi-threaded execution)
- `WEALTHPILOT_COMPLIANCE_SECRET` (optional environment variable): overrides the default HMAC signing key used between `ComplianceGateAgent` and `TradeExecutionAgent`.

---

## 6. One-Command Execution

Run the complete 50-account, 24-month simulation and invariant verification end-to-end with one command:

```bash
# Local Python one-command execution:
python scripts/run_all.py --config configs/default_simulation.yaml

# Single-command Docker build & execution:
docker build -t wealthpilot-ai:1.0.0 . && docker run --rm wealthpilot-ai:1.0.0
```

On the reference environment (Python 3.14.6, Windows 11, 16 logical CPUs), this finishes in **3.749 seconds** (within the 3-minute budget) with `0` compliance breaches, `0` unsuitable executed trades, `0` invariant failures, and `0` processing failures, writing outputs to `outputs/default_run/`:
- `simulation_summary.json`
- `account_metrics.csv`
- `audit_ledger.csv`
- `client_profiles.csv`
- `final_portfolios.csv`

You can also invoke the installed CLI directly:
```bash
wealthpilot --config configs/default_simulation.yaml
```

---

## 7. Testing Instructions

Run all 22 automated tests across unit, integration, adversarial, and invariant suites:
```bash
python -m pytest
```
Run specific suites individually:
```bash
python -m pytest tests/unit
python -m pytest tests/integration
python -m pytest tests/adversarial
python -m pytest tests/invariants
```

---

## 8. Benchmark Instructions

Run the empirical benchmark suite across sequential, 4-worker concurrent, multi-seed (`42`, `101`, `2026`), and account-scaling (`10`, `25`, `50`, `100` accounts) configurations:
```bash
python benchmarks/run_benchmarks.py
```
Results are saved to [benchmarks/benchmark_results.json](benchmarks/benchmark_results.json) and [benchmarks/benchmark_report.md](benchmarks/benchmark_report.md).
