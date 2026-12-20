"""
Pre-0.47 `apply_pins(on_overshoot="allow")` behaviour, kept reachable for
tests that need an IDENTITY-BROKEN frame as a fixture (to exercise
enforce_identities, reconcile, validate_pins, hedge-ratio derivation ...)
or that pin the sibling engine's own feasibility bookkeeping.

Since v0.47.0 (BFR-04) the public `apply_pins` never returns such a
frame: it raises PinConflictError by default and returns the unmodified
input under on_overshoot="report". The public contract is covered in
tests/test_bfr_pins.py.
"""
from b2b_revenue_forecasting.pins import _apply_pins_legacy


def apply_pins_allow(quotas_long, pins, **kwargs):
    kwargs.setdefault("on_overshoot", "allow")
    return _apply_pins_legacy(quotas_long, pins, **kwargs)
