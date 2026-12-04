"""ClientProfilingAgent: derives suitability constraints and checks mandate feasibility."""

import numpy as np
from pydantic import BaseModel
from scipy.optimize import linprog

from wealthpilot.agents.base import BaseAgent, SCIPY_SOLVER_LOCK
from wealthpilot.data.universe import ASSET_UNIVERSE, CASH_TICKER
from wealthpilot.models.client import ClientProfile, ClientSuitabilityPolicy
from wealthpilot.models.enums import AssetClass


class ClientProfilingInput(BaseModel):
    profile: ClientProfile


class ClientProfilingAgent(BaseAgent[ClientProfilingInput, ClientSuitabilityPolicy]):
    """Evaluates asset eligibility and mathematical feasibility of client restrictions."""

    def __init__(self) -> None:
        super().__init__("ClientProfilingAgent")

    def _execute(self, payload: ClientProfilingInput) -> ClientSuitabilityPolicy:
        profile = payload.profile
        eligible_tickers: list[str] = []
        ineligible_reasons: dict[str, str] = {}
        upper_bounds: dict[str, float] = {}
        lower_bounds: dict[str, float] = {}

        for asset in ASSET_UNIVERSE:
            reasons: list[str] = []
            if asset.ticker in profile.restricted_tickers:
                reasons.append("explicitly restricted ticker")
            if asset.asset_class in profile.excluded_asset_classes:
                reasons.append(f"excluded asset class {asset.asset_class.value}")
            if asset.risk_tier > profile.max_asset_risk_tier:
                reasons.append(
                    f"asset risk tier {asset.risk_tier} exceeds max {profile.max_asset_risk_tier}"
                )

            if reasons:
                ineligible_reasons[asset.ticker] = "; ".join(reasons)
                lower_bounds[asset.ticker] = 0.0
                upper_bounds[asset.ticker] = 0.0
            else:
                eligible_tickers.append(asset.ticker)
                if asset.ticker == CASH_TICKER:
                    lower_bounds[asset.ticker] = profile.min_cash_reserve
                    upper_bounds[asset.ticker] = 1.0
                else:
                    lower_bounds[asset.ticker] = 0.0
                    upper_bounds[asset.ticker] = profile.max_single_asset_weight

        infeasibility_reasons: list[str] = []

        if not eligible_tickers:
            infeasibility_reasons.append("No eligible assets remain after applying exclusions.")
        if profile.min_cash_reserve > 0.0 and CASH_TICKER not in eligible_tickers:
            infeasibility_reasons.append(
                f"min_cash_reserve={profile.min_cash_reserve:.2%} requires {CASH_TICKER} eligibility."
            )

        total_upper = sum(upper_bounds.values())
        total_lower = sum(lower_bounds.values())
        if total_upper < 1.0 - 1e-7:
            infeasibility_reasons.append(
                f"Sum of upper weight bounds ({total_upper:.4f}) is below 1.0."
            )
        if total_lower > 1.0 + 1e-7:
            infeasibility_reasons.append(
                f"Sum of lower weight bounds ({total_lower:.4f}) exceeds 1.0."
            )

        non_eq_max = sum(
            upper_bounds[a.ticker]
            for a in ASSET_UNIVERSE
            if a.asset_class != AssetClass.EQUITY
        )
        if 1.0 - non_eq_max > profile.max_equity_weight + 1e-7:
            infeasibility_reasons.append(
                f"Non-equity capacity ({non_eq_max:.4f}) forces equity weight above "
                f"max_equity_weight ({profile.max_equity_weight:.4f})."
            )

        # Exact linear programming check for ESG + equity + box constraints feasibility
        if not infeasibility_reasons and profile.min_esg_score > 0.0:
            n = len(ASSET_UNIVERSE)
            c_obj = -np.array([a.esg_score for a in ASSET_UNIVERSE], dtype=np.float64)
            eq_row = np.array(
                [1.0 if a.asset_class == AssetClass.EQUITY else 0.0 for a in ASSET_UNIVERSE],
                dtype=np.float64,
            )
            a_ub = eq_row.reshape(1, n)
            b_ub = np.array([profile.max_equity_weight], dtype=np.float64)
            a_eq = np.ones((1, n), dtype=np.float64)
            b_eq = np.array([1.0], dtype=np.float64)
            bounds = [(lower_bounds[a.ticker], upper_bounds[a.ticker]) for a in ASSET_UNIVERSE]

            with SCIPY_SOLVER_LOCK:
                res = linprog(
                    c=c_obj,
                    A_ub=a_ub,
                    b_ub=b_ub,
                    A_eq=a_eq,
                    b_eq=b_eq,
                    bounds=bounds,
                )
            if not res.success:
                infeasibility_reasons.append(
                    "Linear suitability constraints have no feasible solution."
                )
            else:
                max_esg = float(-res.fun)
                if max_esg < profile.min_esg_score - 1e-5:
                    infeasibility_reasons.append(
                        f"Maximum achievable ESG score ({max_esg:.2f}) is below "
                        f"min_esg_score ({profile.min_esg_score:.2f})."
                    )

        return ClientSuitabilityPolicy(
            account_id=profile.account_id,
            is_feasible=len(infeasibility_reasons) == 0,
            infeasibility_reasons=infeasibility_reasons,
            eligible_tickers=eligible_tickers,
            ineligible_reasons=ineligible_reasons,
            upper_bounds=upper_bounds,
            lower_bounds=lower_bounds,
            effective_max_volatility=profile.max_annual_volatility,
            effective_max_equity_weight=profile.max_equity_weight,
            effective_min_cash_reserve=profile.min_cash_reserve,
            effective_min_esg_score=profile.min_esg_score,
            effective_risk_aversion=profile.risk_aversion,
        )
