"""Counting (instead of hiding) feature-extraction failures."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.utils.logging_utils import get_logger

log = get_logger(__name__)


class FeatureExtractionError(RuntimeError):
    """Feature extraction fails systematically for at least one signal."""


@dataclass
class ExtractionDiagnostics:
    attempts: dict[str, int] = field(default_factory=dict)       # signal -> windows attempted
    failures: dict[str, int] = field(default_factory=dict)       # signal -> windows where the extractor raised
    errors: dict[str, dict[str, int]] = field(default_factory=dict)  # signal -> exception type -> count
    first_message: dict[str, str] = field(default_factory=dict)  # signal -> first error text (for debugging)

    def record_ok(self, signal: str) -> None:
        self.attempts[signal] = self.attempts.get(signal, 0) + 1

    def record_failure(self, signal: str, exc: BaseException) -> None:
        self.attempts[signal] = self.attempts.get(signal, 0) + 1
        self.failures[signal] = self.failures.get(signal, 0) + 1
        kind = type(exc).__name__
        self.errors.setdefault(signal, {})[kind] = self.errors.setdefault(signal, {}).get(kind, 0) + 1
        if signal not in self.first_message:
            self.first_message[signal] = f"{kind}: {exc}"
            log.warning("Feature extraction failed for %s (%s); further failures for this signal are only counted.", signal, self.first_message[signal])

    def failure_rate(self, signal: str) -> float:
        n = self.attempts.get(signal, 0)
        return self.failures.get(signal, 0) / n if n else 0.0

    def merge(self, other: "ExtractionDiagnostics") -> None:
        for sig, n in other.attempts.items():
            self.attempts[sig] = self.attempts.get(sig, 0) + n
        for sig, n in other.failures.items():
            self.failures[sig] = self.failures.get(sig, 0) + n
        for sig, d in other.errors.items():
            for k, v in d.items():
                self.errors.setdefault(sig, {})[k] = self.errors.setdefault(sig, {}).get(k, 0) + v
        for sig, m in other.first_message.items():
            self.first_message.setdefault(sig, m)

    def to_dict(self) -> dict[str, Any]:
        return {"attempts": dict(self.attempts), "failures": dict(self.failures), "errors": {k: dict(v) for k, v in self.errors.items()},
                "first_message": dict(self.first_message),
                "failure_rate": {s: self.failure_rate(s) for s in self.attempts}}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ExtractionDiagnostics":
        return cls(dict(d.get("attempts", {})), dict(d.get("failures", {})),
                   {k: dict(v) for k, v in d.get("errors", {}).items()}, dict(d.get("first_message", {})))


def assert_extraction_health(diag: ExtractionDiagnostics, max_failure_rate: float = 0.05, context: str = "") -> None:
    """Raise if any signal's extractor failed on more than ``max_failure_rate`` of windows."""
    bad = {s: diag.failure_rate(s) for s in diag.attempts if diag.failure_rate(s) > max_failure_rate}
    if bad:
        detail = "; ".join(f"{s}: {r:.1%} of {diag.attempts[s]} windows ({diag.first_message.get(s, '')})" for s, r in bad.items())
        raise FeatureExtractionError(f"Systematic feature-extraction failure {context}- {detail}. Training stopped instead of "
                                     "silently imputing the affected features.")
