"""Single source of the package version, plus `require()` (BFR-28)."""
import re
from typing import Tuple

from b2b_revenue_forecasting.errors import VersionRequirementError

__version__ = "0.47.0"


def _parse(v: str) -> Tuple[int, ...]:
    parts = re.findall(r"\d+", v.split("+")[0])
    if not parts:
        raise ValueError(f"Cannot parse version {v!r}.")
    return tuple(int(p) for p in parts[:3])


def _cmp(a: Tuple[int, ...], b: Tuple[int, ...]) -> int:
    n = max(len(a), len(b))
    a, b = a + (0,) * (n - len(a)), b + (0,) * (n - len(b))
    return (a > b) - (a < b)


def require(spec: str) -> str:
    """
    Fail loudly when the importable build is not the one the code expects::

        import b2b_revenue_forecasting as bfr
        bfr.require(">=0.47")          # or ">=0.47,<0.50", "==0.47.0"

    An import-only check passes on ANY old build; this one raises
    VersionRequirementError naming the installed version and where it was
    imported from. Returns the installed version on success.
    """
    ops = {">=": lambda c: c >= 0, "<=": lambda c: c <= 0,
           "==": lambda c: c == 0, "!=": lambda c: c != 0,
           ">": lambda c: c > 0, "<": lambda c: c < 0,
           "~=": None}
    have = _parse(__version__)
    for clause in [c.strip() for c in str(spec).split(",") if c.strip()]:
        m = re.match(r"^(>=|<=|==|!=|~=|>|<)\s*([0-9][0-9A-Za-z.\-+]*)$",
                     clause)
        if not m:
            raise ValueError(
                f"require(): cannot parse {clause!r}; use e.g. '>=0.47' or "
                f"'>=0.47,<0.50'.")
        op, want_s = m.group(1), m.group(2)
        want = _parse(want_s)
        if op == "~=":
            ok = _cmp(have, want) >= 0 and have[:len(want) - 1] == \
                want[:len(want) - 1]
        else:
            ok = ops[op](_cmp(have, want))
        if not ok:
            import b2b_revenue_forecasting as _pkg
            raise VersionRequirementError(
                f"b2b-revenue-forecasting {__version__} is importable from "
                f"{getattr(_pkg, '__file__', '?')!s}, but this code "
                f"requires {spec!r}. Upgrade with:  pip install -U "
                f"b2b-revenue-forecasting")
    return __version__
