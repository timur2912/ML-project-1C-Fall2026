"""The two tools. The same functions produce the dataset and serve the model at inference."""
from __future__ import annotations

import ast
import json
import operator
import re
from datetime import datetime, timedelta, timezone

WEEKDAYS_EN = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def fmt_num(x: float) -> str:
    x = round(float(x), 2)
    return str(int(x)) if x == int(x) else f"{x:.2f}".rstrip("0").rstrip(".")


def _fmt_dt(ts: int) -> str:
    d = datetime.fromtimestamp(int(ts), tz=timezone.utc)
    return f"{d:%Y-%m-%d %H:%M} ({WEEKDAYS_EN[d.weekday()]})"


def unix_to_date(timestamps: list[int] | None = None, items: list[dict] | None = None):
    """v1: timestamps=[...] -> list of dates (positional).
    v2: items=[{"id": .., "ts": ..}] -> {"<id>": date}, so the model never has to align two lists."""
    if items is not None:
        return {str(it["id"]): _fmt_dt(it["ts"]) for it in items}
    return [_fmt_dt(ts) for ts in (timestamps or [])]


PERIOD_RE = re.compile(r"^(today|yesterday|this_week|last_week|last_month|last_(\d+)_days)$")


def period_bounds(now_ts: int, period: str) -> dict:
    """Calendar bounds (UTC, inclusive days) of a named period relative to now_ts.
    period: today | yesterday | this_week | last_week | last_month | last_N_days.
    Weeks start on Monday; last_week = the last full Mon..Sun before the current week."""
    m = PERIOD_RE.match(str(period).strip())
    if not m:
        raise ValueError(f"unknown period {period!r}; use today, yesterday, this_week, last_week, "
                         f"last_month or last_N_days")
    now = datetime.fromtimestamp(int(now_ts), tz=timezone.utc)
    today = now.replace(hour=0, minute=0, second=0, microsecond=0)
    monday = today - timedelta(days=today.weekday())
    kind = m.group(1)
    if kind == "today":
        start = end = today
    elif kind == "yesterday":
        start = end = today - timedelta(days=1)
    elif kind == "this_week":
        start, end = monday, today
    elif kind == "last_week":
        start = monday - timedelta(days=7)
        end = start + timedelta(days=6)
    elif kind == "last_month":
        end = today.replace(day=1) - timedelta(days=1)
        start = end.replace(day=1)
    else:
        n = int(m.group(2))
        start, end = today - timedelta(days=n - 1), today
    return {"now": _fmt_dt(int(now.timestamp())), "start": f"{start:%Y-%m-%d}", "end": f"{end:%Y-%m-%d}"}


_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.USub: operator.neg,
}


def calculator(expression: str) -> str:
    """Safe arithmetic evaluator: + - * / and parentheses."""

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        raise ValueError(f"unsupported syntax: {ast.dump(node)}")

    return fmt_num(ev(ast.parse(str(expression).strip(), mode="eval")))


CALCULATOR_TOOL = {
    "type": "function",
    "function": {
        "name": "calculator",
        "description": "Evaluate an arithmetic expression with + - * / and parentheses.",
        "parameters": {
            "type": "object",
            "properties": {"expression": {"type": "string"}},
            "required": ["expression"],
        },
    },
}

# v1 tool set (experiment iteration 1)
TOOLS_V1 = [
    {
        "type": "function",
        "function": {
            "name": "unix_to_date",
            "description": "Convert unix timestamps (seconds, UTC) to human-readable dates with weekday.",
            "parameters": {
                "type": "object",
                "properties": {"timestamps": {"type": "array", "items": {"type": "integer"}}},
                "required": ["timestamps"],
            },
        },
    },
    CALCULATOR_TOOL,
]

# v2 tool set: dates keyed by id, explicit period bounds tool
TOOLS_V2 = [
    {
        "type": "function",
        "function": {
            "name": "unix_to_date",
            "description": "Convert unix timestamps (seconds, UTC) to human-readable dates with weekday. "
                           "Returns a mapping id -> date.",
            "parameters": {
                "type": "object",
                "properties": {
                    "items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {"id": {"type": "integer"}, "ts": {"type": "integer"}},
                            "required": ["id", "ts"],
                        },
                    }
                },
                "required": ["items"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "period_bounds",
            "description": "Calendar bounds (UTC, inclusive days) of a named period relative to now_ts. "
                           "Weeks start on Monday; last_week is the last full Mon-Sun before the current week.",
            "parameters": {
                "type": "object",
                "properties": {
                    "now_ts": {"type": "integer"},
                    "period": {
                        "type": "string",
                        "description": "today | yesterday | this_week | last_week | last_month | last_N_days",
                    },
                },
                "required": ["now_ts", "period"],
            },
        },
    },
    CALCULATOR_TOOL,
]

TOOLS = TOOLS_V2

REGISTRY = {"unix_to_date": unix_to_date, "calculator": calculator, "period_bounds": period_bounds}


def execute(name: str, arguments: dict | str) -> tuple[str, bool]:
    """Run a tool call. Returns (json_result_string, ok). Errors are returned as text so the
    model can recover, and ok=False lets the evaluator count them."""
    try:
        if isinstance(arguments, str):
            arguments = json.loads(arguments)
        fn = REGISTRY[name]
        result = fn(**arguments)
        return json.dumps(result, ensure_ascii=False), True
    except Exception as e:  # noqa: BLE001
        return json.dumps({"error": f"{type(e).__name__}: {e}"}, ensure_ascii=False), False
