from typing import List


def calculate(operation: str, operands: List[float]) -> float:
    op = operation.lower().strip()
    if op == "sum":
        return float(sum(operands))
    if op == "subtract":
        if len(operands) < 2:
            raise ValueError("subtract requires at least 2 operands")
        result = operands[0]
        for x in operands[1:]:
            result -= x
        return float(result)
    if op == "multiply":
        result = 1.0
        for x in operands:
            result *= x
        return float(result)
    if op == "divide":
        if len(operands) != 2:
            raise ValueError("divide requires exactly 2 operands")
        if operands[1] == 0:
            raise ValueError("division by zero")
        return float(operands[0] / operands[1])
    if op in ("yoy_pct", "percent_change"):
        if len(operands) != 2:
            raise ValueError("percent_change requires [old, new]")
        old, new = operands
        if old == 0:
            raise ValueError("old value cannot be zero for percent change")
        return float(((new - old) / old) * 100.0)
    raise ValueError(f"Unsupported operation: {operation}")
