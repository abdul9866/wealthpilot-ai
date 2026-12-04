"""Base agent contract and domain exceptions."""

from abc import ABC, abstractmethod
import threading
import time
from typing import Generic, TypeVar

from pydantic import BaseModel

# Global lock protecting non-reentrant SciPy SLSQP Fortran / HiGHS C++ solver internals
SCIPY_SOLVER_LOCK = threading.Lock()

InputT = TypeVar("InputT", bound=BaseModel)
OutputT = TypeVar("OutputT", bound=BaseModel)


class WealthPilotError(Exception):
    """Base exception for WealthPilot AI domain failures."""


class MarketDataError(WealthPilotError):
    """Raised when market snapshot data is missing, corrupt, or non-positive."""


class InfeasibleMandateError(WealthPilotError):
    """Raised when a client's restrictions are mutually contradictory."""


class AuthorizationError(WealthPilotError):
    """Raised when execution is attempted without valid compliance authorization."""


class ExecutionRollbackError(WealthPilotError):
    """Raised when trade execution fails mid-batch and rolls back state."""


class BaseAgent(ABC, Generic[InputT, OutputT]):
    """Abstract base class enforcing typed schemas and latency instrumentation."""

    name: str

    def __init__(self, name: str | None = None) -> None:
        self.name = name or self.__class__.__name__
        self.last_latency_ms: float = 0.0

    def run(self, payload: InputT) -> OutputT:
        """Execute the agent on a validated payload and record runtime."""
        start = time.perf_counter()
        try:
            result = self._execute(payload)
            return result
        finally:
            self.last_latency_ms = (time.perf_counter() - start) * 1000.0

    @abstractmethod
    def _execute(self, payload: InputT) -> OutputT:
        """Implement domain logic for this agent."""
