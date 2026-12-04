"""Deterministic generator for 50 distinct client profiles across 5 risk tiers."""

import numpy as np

from wealthpilot.models.client import ClientProfile
from wealthpilot.models.enums import AssetClass, RiskProfileTier

_TIER_PARAMETERS: dict[RiskProfileTier, dict] = {
    RiskProfileTier.CONSERVATIVE: {
        "max_vol_range": (0.045, 0.065),
        "max_eq_range": (0.15, 0.25),
        "min_cash_range": (0.10, 0.20),
        "max_conc_range": (0.25, 0.35),
        "max_asset_tier": 3,
        "max_dd_range": (0.06, 0.10),
        "risk_aversion_range": (7.0, 10.0),
        "horizon_range": (2, 7),
    },
    RiskProfileTier.MODERATE_CONSERVATIVE: {
        "max_vol_range": (0.070, 0.095),
        "max_eq_range": (0.35, 0.45),
        "min_cash_range": (0.07, 0.12),
        "max_conc_range": (0.22, 0.30),
        "max_asset_tier": 4,
        "max_dd_range": (0.10, 0.15),
        "risk_aversion_range": (4.5, 6.8),
        "horizon_range": (4, 12),
    },
    RiskProfileTier.BALANCED: {
        "max_vol_range": (0.100, 0.130),
        "max_eq_range": (0.55, 0.65),
        "min_cash_range": (0.04, 0.08),
        "max_conc_range": (0.20, 0.28),
        "max_asset_tier": 4,
        "max_dd_range": (0.15, 0.22),
        "risk_aversion_range": (2.8, 4.4),
        "horizon_range": (6, 18),
    },
    RiskProfileTier.GROWTH: {
        "max_vol_range": (0.135, 0.165),
        "max_eq_range": (0.72, 0.82),
        "min_cash_range": (0.02, 0.05),
        "max_conc_range": (0.22, 0.30),
        "max_asset_tier": 5,
        "max_dd_range": (0.22, 0.28),
        "risk_aversion_range": (1.6, 2.7),
        "horizon_range": (10, 25),
    },
    RiskProfileTier.AGGRESSIVE: {
        "max_vol_range": (0.170, 0.210),
        "max_eq_range": (0.85, 0.95),
        "min_cash_range": (0.02, 0.04),
        "max_conc_range": (0.25, 0.35),
        "max_asset_tier": 5,
        "max_dd_range": (0.28, 0.35),
        "risk_aversion_range": (0.8, 1.5),
        "horizon_range": (15, 30),
    },
}

_FIRST_NAMES = (
    "Aarav", "Ananya", "Vikram", "Priya", "Rohan", "Meera", "Karthik", "Divya", "Siddharth", "Neha",
    "Arjun", "Kavya", "Aditya", "Sneha", "Rahul", "Ishita", "Nikhil", "Pooja", "Varun", "Rhea",
    "Manish", "Tanvi", "Suresh", "Shreya", "Gaurav", "Nandini", "Deepak", "Aditi", "Pranav", "Ritika",
    "Harsh", "Swati", "Kunal", "Bhavna", "Tarun", "Sakshi", "Yash", "Aishwarya", "Vivek", "Kriti",
    "Rajesh", "Pallavi", "Abhishek", "Simran", "Mayank", "Nisha", "Rishi", "Zoya", "Dev", "Maya",
)

_LAST_NAMES = (
    "Sharma", "Patel", "Iyer", "Nair", "Mehta", "Reddy", "Gupta", "Verma", "Joshi", "Kulkarni",
    "Rao", "Malhotra", "Kapoor", "Desai", "Bhat", "Chatterjee", "Sen", "Bose", "Menon", "Agarwal",
)


def generate_client_profiles(num_accounts: int = 50, seed: int = 42) -> list[ClientProfile]:
    """Deterministically generate distinct client mandates across all 5 risk tiers."""
    if num_accounts < 1:
        raise ValueError("num_accounts must be >= 1.")

    rng = np.random.Generator(np.random.PCG64(seed + 1009))
    tiers = list(RiskProfileTier)
    profiles: list[ClientProfile] = []

    for idx in range(num_accounts):
        tier = tiers[idx % len(tiers)]
        spec = _TIER_PARAMETERS[tier]

        account_id = f"ACC-{idx + 1:03d}"
        first = _FIRST_NAMES[idx % len(_FIRST_NAMES)]
        last = _LAST_NAMES[(idx * 7 + 3) % len(_LAST_NAMES)]
        client_name = f"{first} {last}"

        # Log-uniform AUM between $50k and $5M
        capital = float(round(np.exp(rng.uniform(np.log(50_000.0), np.log(5_000_000.0))), 2))
        max_vol = float(round(rng.uniform(*spec["max_vol_range"]), 4))
        max_eq = float(round(rng.uniform(*spec["max_eq_range"]), 4))
        min_cash = float(round(rng.uniform(*spec["min_cash_range"]), 4))
        max_conc = float(round(rng.uniform(*spec["max_conc_range"]), 4))
        max_dd = float(round(rng.uniform(*spec["max_dd_range"]), 4))
        risk_aversion = float(round(rng.uniform(*spec["risk_aversion_range"]), 3))
        horizon = int(rng.integers(spec["horizon_range"][0], spec["horizon_range"][1] + 1))
        drift_thresh = float(round(rng.uniform(0.03, 0.06), 4))

        excluded_classes: list[AssetClass] = []
        restricted_tickers: list[str] = []

        # Diverse realistic mandates: ESG floors, commodity/REIT/EM/HY exclusions
        if idx % 4 == 1:
            excluded_classes.append(AssetClass.COMMODITIES)
        if idx % 5 == 2:
            excluded_classes.append(AssetClass.REAL_ASSETS)
        if idx % 3 == 0:
            restricted_tickers.append("HY_CORP_BOND")
        if idx % 7 == 0 and tier in (RiskProfileTier.CONSERVATIVE, RiskProfileTier.MODERATE_CONSERVATIVE):
            restricted_tickers.append("EM_EQ")

        # Roughly 35% of clients carry an explicit ESG floor (68-78, always achievable given 85-90 ESG bonds/cash)
        min_esg = float(round(rng.uniform(68.0, 77.0), 1)) if idx % 3 == 1 else 0.0

        profiles.append(
            ClientProfile(
                account_id=account_id,
                client_name=client_name,
                risk_tier=tier,
                initial_capital=capital,
                horizon_years=horizon,
                max_annual_volatility=max_vol,
                max_single_asset_weight=max_conc,
                max_equity_weight=max_eq,
                min_cash_reserve=min_cash,
                max_asset_risk_tier=spec["max_asset_tier"],
                min_esg_score=min_esg,
                max_drawdown_tolerance=max_dd,
                rebalance_drift_threshold=drift_thresh,
                excluded_asset_classes=excluded_classes,
                restricted_tickers=restricted_tickers,
                risk_aversion=risk_aversion,
            )
        )

    return profiles
