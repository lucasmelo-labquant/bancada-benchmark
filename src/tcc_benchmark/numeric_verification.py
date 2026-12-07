"""Check identified numeric fields; never guess the conclusion of free-form text."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation, localcontext


def _number(value) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise TypeError("Use integer or decimal strings, not binary floats or booleans")
    if len(str(value)) > 128:
        raise ValueError("Decimal representation is too long")
    try:
        result = Decimal(value)
    except InvalidOperation as exc:
        raise ValueError("Invalid decimal field") from exc
    if not result.is_finite() or abs(result.adjusted()) > 1000:
        raise ValueError("Finite decimal within supported range required")
    return result


def check_numeric_field(reference: dict, observation: dict | None) -> dict:
    """Return a numeric diagnostic, not a judgment about method or whole-item quality."""
    keys = {"value", "unit", "absolute_tolerance", "relative_tolerance"}
    if not isinstance(reference, dict) or set(reference) != keys:
        raise ValueError("Reference requires value, unit and both explicit tolerances")
    expected = _number(reference["value"])
    absolute = _number(reference["absolute_tolerance"])
    relative = _number(reference["relative_tolerance"])
    if min(absolute, relative) < 0:
        raise ValueError("Tolerances cannot be negative")
    unit = reference["unit"]
    if not isinstance(unit, str) or not unit.strip() or unit != unit.strip():
        raise ValueError("An explicit trimmed reference unit is required")
    base = {
        "state": "undetermined",
        "expected": str(expected),
        "expected_unit": unit,
        "observed": None,
        "observed_unit": None,
        "absolute_error": None,
        "allowed_error": None,
        "diagnostic_only": True,
        "method_evaluated": False,
    }
    if observation is None:
        return dict(base, reason="Identified final field is missing; no free-text extraction")
    if not isinstance(observation, dict) or set(observation) != {"value", "unit"}:
        raise ValueError("Observation requires exactly value and unit")
    try:
        value = _number(observation["value"])
    except (ValueError, TypeError):
        return dict(base, reason="Numeric representation requires review")
    observed_unit = observation["unit"]
    if observed_unit is None or observed_unit == "":
        return dict(base, observed=str(value), reason="Unit is not identified")
    if not isinstance(observed_unit, str) or observed_unit != observed_unit.strip():
        raise ValueError("Observed unit must be a trimmed string or absent")
    with localcontext() as context:
        context.prec = 2200
        error = abs(value - expected)
        tolerance = max(absolute, abs(expected) * relative)
    agrees = observed_unit == unit
    return dict(
        base,
        state="met" if agrees and error <= tolerance else "not_met",
        observed=str(value),
        observed_unit=observed_unit,
        absolute_error=str(error),
        allowed_error=str(tolerance),
        reason="Numeric tolerance and unit checked" if agrees else "Explicit units differ",
    )


def verify_numeric_fields(references: dict, observations: dict) -> dict:
    """Preserve every expected field, including absent observations, under stable identifiers."""
    if not references or any(not isinstance(key, str) or not key.strip() for key in references):
        raise ValueError("Nonempty identified references required")
    if not isinstance(observations, dict) or set(observations) - set(references):
        raise ValueError("Unknown observation identifier")
    return {
        key: check_numeric_field(reference, observations.get(key))
        for key, reference in references.items()
    }
