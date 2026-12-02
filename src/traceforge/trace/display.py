"""How numbers are shown in generated text. Display only; never used to compare values."""

from __future__ import annotations

from decimal import ROUND_HALF_EVEN, Decimal, localcontext


def number(value) -> str:
    """Six significant digits, half-even, no trailing zeros (SimPhysQA's display convention)."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, list):
        return "[" + ", ".join(number(v) for v in value) + "]"
    if isinstance(value, str):
        return value
    exact = Decimal(str(value))
    if exact == 0:
        return "0"
    with localcontext() as context:
        context.rounding = ROUND_HALF_EVEN
        text = format(exact, ".6g")
    mantissa, marker, exponent = text.lower().partition("e")
    if "." in mantissa:
        mantissa = mantissa.rstrip("0").rstrip(".")
    return mantissa + (f"e{int(exponent)}" if marker else "")
