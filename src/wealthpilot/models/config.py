"""Simulation configuration schema with strict validation."""

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, model_validator


class SimulationSection(BaseModel):
    num_accounts: int = Field(default=50, ge=1, le=5000)
    horizon_months: int = Field(default=24, ge=1, le=360)
    warmup_months: int = Field(default=12, ge=3, le=120)
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    concurrency_workers: int = Field(default=1, ge=1, le=64)
    output_dir: str = Field(default="outputs/default_run", min_length=1)
    min_trade_notional: float = Field(default=100.0, ge=0.0, le=10000.0)


class MarketSection(BaseModel):
    lookback_window: int = Field(default=12, ge=3, le=120)
    shrinkage_return_weight: float = Field(default=0.35, ge=0.0, le=1.0)
    shrinkage_cov_alpha: float = Field(default=0.20, ge=0.01, le=1.0)


class OptimizationSection(BaseModel):
    turnover_penalty: float = Field(default=0.05, ge=0.0, le=10.0)
    volatility_safety_margin: float = Field(default=0.99, gt=0.5, le=1.0)
    max_solver_iterations: int = Field(default=250, ge=20, le=2000)


class ComplianceSection(BaseModel):
    hmac_secret_env: str = Field(default="WEALTHPILOT_COMPLIANCE_SECRET", min_length=1)
    default_secret: str = Field(
        default="wealthpilot-deterministic-compliance-key-v1", min_length=8
    )
    weight_tolerance: float = Field(default=0.0001, gt=0.0, le=0.01)


class SimulationConfig(BaseModel):
    simulation: SimulationSection = Field(default_factory=SimulationSection)
    market: MarketSection = Field(default_factory=MarketSection)
    optimization: OptimizationSection = Field(default_factory=OptimizationSection)
    compliance: ComplianceSection = Field(default_factory=ComplianceSection)

    @model_validator(mode="after")
    def validate_lookback_vs_warmup(self) -> "SimulationConfig":
        if self.market.lookback_window > self.simulation.warmup_months:
            raise ValueError(
                f"market.lookback_window ({self.market.lookback_window}) cannot exceed "
                f"simulation.warmup_months ({self.simulation.warmup_months})."
            )
        return self

    @classmethod
    def from_yaml(cls, path: str | Path) -> "SimulationConfig":
        with Path(path).open("r", encoding="utf-8") as handle:
            raw: Any = yaml.safe_load(handle)
        if not isinstance(raw, dict):
            raise ValueError(f"Invalid configuration YAML at {path}: expected mapping.")
        return cls.model_validate(raw)
