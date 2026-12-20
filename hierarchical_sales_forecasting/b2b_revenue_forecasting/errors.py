"""
Structured exceptions and the warning hierarchy (BFR-13, BFR-28).

Every warning the package emits about allocation basis, sign handling or
identity breaks derives from :class:`BFRWarning`, so callers can filter
one family instead of silencing everything::

    warnings.simplefilter("error", bfr.IdentityBreakWarning)
    warnings.simplefilter("ignore", bfr.ZeroBaselineWarning)

All warning classes also derive from ``UserWarning`` so pre-0.47 filters
keep working.
"""
from typing import Any, Dict, List, Optional

_MAX_MESSAGE = 1500


def truncate_message(text: str, limit: int = _MAX_MESSAGE) -> str:
    """Cap a diagnostic message so it fits downstream field limits
    (e.g. a spreadsheet cell); the tail says how much was cut."""
    text = str(text)
    if limit is None or len(text) <= limit:
        return text
    cut = len(text) - limit
    return text[:limit].rstrip() + f" ... [+{cut} chars truncated]"


class BFRWarning(UserWarning):
    """Base class of every b2b_revenue_forecasting warning."""


class ZeroMetricAllocationWarning(BFRWarning):
    """A leaf with no metric signal received money (carve-out or equal
    fallback)."""


class NegativeTargetWarning(BFRWarning):
    """A negative target was cascaded or dropped under a non-default
    sign policy."""


class IdentityBreakWarning(BFRWarning):
    """A parent != sum(children) or pin-total identity does not hold."""


class ZeroBaselineWarning(BFRWarning):
    """A zero-baseline row received money and its hedge ratio had to be
    derived."""


class BFRError(ValueError):
    """Base class of structured b2b_revenue_forecasting errors."""


class NegativeTargetError(BFRError):
    """Negative targets met ``sign_policy="error"`` (BFR-01)."""

    def __init__(self, message: str, rows: Optional[List[Dict[str, Any]]] = None,
                 total: float = 0.0):
        super().__init__(truncate_message(message))
        self.rows = list(rows or [])
        self.total = float(total)


class PinConflictError(BFRError):
    """A pin / lock / floor combination cannot be satisfied (BFR-13).

    Attributes are data, so nothing has to be regex-parsed out of the
    message: ``cell`` (the hard cell or cascade keys), ``pins`` / ``locks``
    / ``floors`` (refs in the minimal conflicting set), ``residual`` (the
    amount that cannot be placed) and ``candidate_absorbers`` (nodes that
    could take it if freed).
    """

    def __init__(self, message: str, cell: Optional[Dict[str, Any]] = None,
                 pins: Optional[List[str]] = None,
                 locks: Optional[List[str]] = None,
                 floors: Optional[List[str]] = None,
                 residual: float = 0.0,
                 candidate_absorbers: Optional[List[str]] = None):
        super().__init__(truncate_message(message))
        self.cell = dict(cell or {})
        self.pins = list(pins or [])
        self.locks = list(locks or [])
        self.floors = list(floors or [])
        self.residual = float(residual)
        self.candidate_absorbers = list(candidate_absorbers or [])


class EmptyScopeError(PinConflictError):
    """A pin's node/scope matched no rows (BFR-22)."""


class FloorError(BFRError):
    """Floors exceed their cell target or reference unknown leaves
    (BFR-08)."""

    def __init__(self, message: str, rows: Optional[List[Dict[str, Any]]] = None):
        super().__init__(truncate_message(message))
        self.rows = list(rows or [])


class PolicyError(BFRError):
    """A person-target policy is missing or an event type is unknown
    (BFR-31)."""


class VerificationError(BFRError):
    """A fail-closed gate found failing checks (BFR-14 / BFR-36)."""

    def __init__(self, message: str, checks: Any = None):
        super().__init__(truncate_message(message))
        self.checks = checks


class CrosswalkError(BFRError):
    """A hierarchy crosswalk is not one-to-one or leaves ids unmapped
    (BFR-17)."""

    def __init__(self, message: str, problems: Any = None):
        super().__init__(truncate_message(message))
        self.problems = problems


class VersionRequirementError(ImportError):
    """``bfr.require()`` found an incompatible installed version."""
