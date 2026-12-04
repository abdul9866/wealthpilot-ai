"""Thread-safe idempotency and immutable audit ledgers."""

from datetime import datetime, timezone
import threading

from wealthpilot.models.compliance import AuditRecord


class IdempotencyLedger:
    """Thread-safe registry preventing duplicate execution of trade idempotency keys."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._keys: set[str] = set()

    def contains(self, key: str) -> bool:
        with self._lock:
            return key in self._keys

    def claim_if_absent(self, key: str) -> bool:
        """Atomically reserve key; returns True if newly claimed, False if duplicate."""
        with self._lock:
            if key in self._keys:
                return False
            self._keys.add(key)
            return True

    def claim_batch(self, keys: list[str]) -> tuple[bool, list[str]]:
        """Atomically verify and claim all keys in a batch; returns (ok, duplicates)."""
        with self._lock:
            seen_local: set[str] = set()
            duplicates: list[str] = []
            for key in keys:
                if key in self._keys or key in seen_local:
                    duplicates.append(key)
                seen_local.add(key)
            if duplicates:
                return False, duplicates
            self._keys.update(keys)
            return True, []

    def size(self) -> int:
        with self._lock:
            return len(self._keys)


class AuditLedger:
    """Thread-safe append-only audit trail of all proposed, approved, rejected, and executed trades."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._records: list[AuditRecord] = []

    def append(self, record: AuditRecord) -> None:
        with self._lock:
            self._records.append(record)

    def extend(self, records: list[AuditRecord]) -> None:
        with self._lock:
            self._records.extend(records)

    def records(self) -> list[AuditRecord]:
        with self._lock:
            return list(self._records)

    @staticmethod
    def utc_now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()
