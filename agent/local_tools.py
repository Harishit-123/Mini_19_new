"""Bounded, deterministic tools with no network or filesystem access."""

import ast
import math
import operator
import statistics


_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _eval(node, budget):
    budget[0] -= 1
    if budget[0] < 0:
        raise ValueError("Expression is too complex.")
    if isinstance(node, ast.Expression):
        return _eval(node.body, budget)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        value = float(node.value)
        if not math.isfinite(value) or abs(value) > 1e100:
            raise ValueError("The number is outside the supported range.")
        return value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        left = _eval(node.left, budget)
        right = _eval(node.right, budget)
        if isinstance(node.op, ast.Pow) and abs(right) > 10:
            raise ValueError("Exponent magnitude must be 10 or less.")
        if isinstance(node.op, (ast.Div, ast.Mod)) and right == 0:
            raise ValueError("Division by zero is not allowed.")
        value = _BINARY[type(node.op)](left, right)
    elif isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        value = _UNARY[type(node.op)](_eval(node.operand, budget))
    else:
        raise ValueError("Use numbers and basic arithmetic operators only.")
    if not math.isfinite(value) or abs(value) > 1e100:
        raise ValueError("The result is outside the supported range.")
    return value


def calculate(expression):
    if not isinstance(expression, str) or not 1 <= len(expression) <= 200:
        raise ValueError("Expression must be 1–200 characters.")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError("Expression is not valid arithmetic.") from exc
    try:
        result = _eval(tree, [64])
    except OverflowError as exc:
        raise ValueError("The result is outside the supported range.") from exc
    if result.is_integer() and abs(result) < 1e15:
        result = int(result)
    return {"expression": expression, "result": result}


_UNIT_FACTORS = {
    "m": ("length", 1.0), "meter": ("length", 1.0), "meters": ("length", 1.0),
    "km": ("length", 1000.0), "kilometer": ("length", 1000.0), "kilometers": ("length", 1000.0),
    "cm": ("length", 0.01), "mm": ("length", 0.001), "mile": ("length", 1609.344), "miles": ("length", 1609.344),
    "kg": ("mass", 1.0), "kilogram": ("mass", 1.0), "kilograms": ("mass", 1.0),
    "g": ("mass", 0.001), "gram": ("mass", 0.001), "grams": ("mass", 0.001),
    "lb": ("mass", 0.45359237), "lbs": ("mass", 0.45359237), "pound": ("mass", 0.45359237), "pounds": ("mass", 0.45359237),
    "l": ("volume", 1.0), "liter": ("volume", 1.0), "liters": ("volume", 1.0), "ml": ("volume", 0.001),
}


def convert_units(value, from_unit, to_unit):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("Value must be a finite number.")
    source = from_unit.strip().casefold()
    target = to_unit.strip().casefold()
    if source in {"c", "celsius", "°c"} and target in {"f", "fahrenheit", "°f"}:
        result = float(value) * 9 / 5 + 32
    elif source in {"f", "fahrenheit", "°f"} and target in {"c", "celsius", "°c"}:
        result = (float(value) - 32) * 5 / 9
    elif source in _UNIT_FACTORS and target in _UNIT_FACTORS:
        source_kind, source_factor = _UNIT_FACTORS[source]
        target_kind, target_factor = _UNIT_FACTORS[target]
        if source_kind != target_kind:
            raise ValueError("Units must belong to the same measurement type.")
        result = float(value) * source_factor / target_factor
    elif source == target:
        result = float(value)
    else:
        raise ValueError("Supported units: length (m, km, cm, mm, miles), mass (kg, g, lb), volume (L, mL), temperature (C, F).")
    return {"value": value, "from_unit": from_unit, "to_unit": to_unit, "result": round(result, 8)}


def calculate_statistics(values):
    """Return basic descriptive statistics for a bounded numeric list."""
    if not isinstance(values, list) or not 1 <= len(values) <= 1000:
        raise ValueError("Provide a list containing 1–1000 numbers.")
    clean = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("Every value must be numeric.")
        number = float(value)
        if not math.isfinite(number) or abs(number) > 1e100:
            raise ValueError("Values must be finite and within the supported range.")
        clean.append(number)
    total = math.fsum(clean)
    if not math.isfinite(total):
        raise ValueError("The sum is outside the supported range.")
    return {
        "count": len(clean),
        "sum": total,
        "mean": statistics.fmean(clean),
        "median": statistics.median(clean),
        "minimum": min(clean),
        "maximum": max(clean),
    }
