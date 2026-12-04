"""Exports structured simulation outputs (JSON, CSV) for auditing and analysis."""

import json
from pathlib import Path

import pandas as pd

from wealthpilot.engine.simulator import SimulationResult


def export_simulation_artifacts(result: SimulationResult, output_dir: str | Path) -> dict[str, Path]:
    """Write summary JSON, account metrics CSV, final portfolios CSV, and audit ledger CSV."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    summary_path = out / "simulation_summary.json"
    summary_path.write_text(result.summary.model_dump_json(indent=2), encoding="utf-8")

    metrics_df = pd.DataFrame([m.model_dump() for m in result.account_metrics])
    metrics_path = out / "account_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)

    audit_df = pd.DataFrame([r.model_dump() for r in result.audit_records])
    audit_path = out / "audit_ledger.csv"
    audit_df.to_csv(audit_path, index=False)

    profiles_df = pd.DataFrame([p.model_dump() for p in result.profiles])
    profiles_path = out / "client_profiles.csv"
    profiles_df.to_csv(profiles_path, index=False)

    final_rows = []
    for account_id, state in sorted(result.final_states.items()):
        final_rows.append(
            {
                "account_id": account_id,
                "initial_capital": state.initial_capital,
                "final_cash": round(state.cash, 4),
                "final_nav": round(state.nav_history[-1], 4) if state.nav_history else state.cash,
                "realized_pnl": round(state.realized_pnl, 4),
                "cumulative_tx_costs": round(state.cumulative_transaction_costs, 4),
                "positions_json": json.dumps(
                    {k: round(v, 6) for k, v in sorted(state.positions.items())}
                ),
            }
        )
    final_path = out / "final_portfolios.csv"
    pd.DataFrame(final_rows).to_csv(final_path, index=False)

    return {
        "summary": summary_path,
        "metrics": metrics_path,
        "audit": audit_path,
        "profiles": profiles_path,
        "final_portfolios": final_path,
    }
