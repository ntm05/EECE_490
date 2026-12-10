"""Exact spreadsheet analytics.

LLMs are bad at adding up 300 rows they read as text. For quantitative questions the
model only *plans* a query (which table, filters, group-by, aggregate) as JSON; Python
executes it on the real rows, and the exact result is handed back to the model to phrase.
No model-written code is ever executed.
"""
from __future__ import annotations

import re
from typing import List, Optional, Tuple

from . import ollama_client as llm
from .knowledge import tokenize

QUANT = re.compile(r"\b(total|sum|average|avg|mean|median|how many|count|number of|highest|lowest|largest|"
                   r"smallest|maximum|minimum|max|min|top\s*\d*|bottom\s*\d*|most|least|rank|ranking|compare|"
                   r"per (month|quarter|department|region|project|year)|by (month|quarter|department|region|"
                   r"project|vendor|year|category)|over budget|under budget|exceed|more than|less than|greater|"
                   r"combien|total des|moyenne|مجموع|كم|متوسط)\b", re.I)
OPS = {"sum", "mean", "median", "count", "min", "max", "list"}


def is_quantitative(question: str) -> bool:
    return bool(QUANT.search(question))


def _col_desc(table: dict, j: int) -> str:
    values = [r[j] for r in table["rows"] if str(r[j]).strip() != ""]
    nums = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
    name = table["columns"][j]
    if values and len(nums) >= 0.8 * len(values):
        return f"{name} (number, {min(nums):g}..{max(nums):g})"
    distinct = list(dict.fromkeys(str(v) for v in values))
    sample = ", ".join(distinct[:6]) + (f", ... ({len(distinct)} distinct)" if len(distinct) > 6 else "")
    return f"{name} (text: {sample})"


def rank_tables(question: str, tables: List[Tuple[dict, dict]], limit: int = 8):
    q = set(tokenize(question))
    scored = []
    for meta, table in tables:
        words = set(tokenize(table["name"] + " " + meta["title"] + " " + " ".join(table["columns"])))
        cells = set(tokenize(" ".join(str(r[j]) for r in table["rows"][:300] for j in range(len(r))
                                      if isinstance(r[j], str))))
        score = 2 * len(q & words) + len(q & cells)
        scored.append((score, meta, table))
    scored.sort(key=lambda x: -x[0])
    return [(m, t) for s, m, t in scored[:limit] if s > 0]


def plan(model: str, question: str, candidates, num_ctx: int) -> Optional[dict]:
    lines = []
    for i, (meta, table) in enumerate(candidates, 1):
        cols = "; ".join(_col_desc(table, j) for j in range(len(table["columns"])))
        lines.append(f"T{i}: '{table['name']}' ({len(table['rows'])} rows) columns: {cols}")
    prompt = (
        "You plan exact calculations over company spreadsheets. Tables:\n" + "\n".join(lines) +
        f"\n\nQuestion: {question}\n\n"
        "If one table can answer the question with a filter/group/aggregate, return JSON:\n"
        '{"table": "T1", "filters": [{"column": "...", "op": "==|!=|>|<|>=|<=|contains", "value": "..."}], '
        '"group_by": ["column"] or [], "metric": {"op": "sum|mean|median|count|min|max|list", "column": "..."}, '
        '"sort": "desc|asc|none", "limit": 10}\n'
        'Use exact column names. To compare two columns write the other column as the value with an @ prefix, '
        'e.g. {"column": "Actual_USD", "op": ">", "value": "@Budget_USD"}. For "which X has the highest Y" use group_by X, op sum (or max), sort desc, limit 1. '
        'If no table fits, return {"table": null}.')
    spec = llm.chat_json(model, [{"role": "user", "content": prompt}], num_ctx=num_ctx, max_tokens=300)
    if not spec or not spec.get("table"):
        return None
    try:
        index = int(str(spec["table"]).strip().upper().lstrip("T")) - 1
        meta, table = candidates[index]
    except (ValueError, IndexError):
        return None
    spec["_meta"], spec["_table"] = meta, table
    return spec


def _match_col(table: dict, name) -> Optional[int]:
    if name is None:
        return None
    name = str(name).strip().lower()
    cols = [c.lower() for c in table["columns"]]
    if name in cols:
        return cols.index(name)
    for i, c in enumerate(cols):
        if name in c or c in name:
            return i
    return None


def _num(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    try:
        return float(str(value).replace(",", "").replace("$", "").replace("%", "").strip())
    except ValueError:
        return None


def _keep(cell, op: str, value) -> bool:
    if op == "contains":
        return str(value).lower() in str(cell).lower()
    a, b = _num(cell), _num(value)
    if op in (">", "<", ">=", "<=") and a is not None and b is not None:
        return {">": a > b, "<": a < b, ">=": a >= b, "<=": a <= b}[op]
    if a is not None and b is not None and op in ("==", "!="):
        return (a == b) == (op == "==")
    equal = str(cell).strip().lower() == str(value).strip().lower()
    return equal if op == "==" else not equal


def execute(spec: dict) -> Optional[dict]:
    table = spec["_table"]
    rows = table["rows"]
    applied = []
    for f in spec.get("filters") or []:
        j = _match_col(table, f.get("column"))
        if j is None:
            continue
        op, value = f.get("op", "=="), f.get("value")
        other = _match_col(table, str(value)[1:]) if isinstance(value, str) and value.startswith("@") else None
        if other is not None:   # column-to-column comparison, e.g. Actual_USD > @Budget_USD
            rows = [r for r in rows if _keep(r[j], op, r[other])]
        else:
            rows = [r for r in rows if _keep(r[j], op, value)]
        applied.append(f"{table['columns'][j]} {op} {f.get('value')}")
    metric = spec.get("metric") or {}
    op = str(metric.get("op", "sum")).lower()
    op = op if op in OPS else "sum"
    mj = _match_col(table, metric.get("column"))
    groups = [g for g in (_match_col(table, g) for g in (spec.get("group_by") or [])) if g is not None]

    def agg(subset):
        if op == "count":
            return len(subset)
        if mj is None:
            return len(subset)
        values = [v for v in (_num(r[mj]) for r in subset) if v is not None]
        if op == "list":
            return ", ".join(str(r[mj]) for r in subset[:30])
        if not values:
            return None
        if op == "sum":
            return sum(values)
        if op == "mean":
            return sum(values) / len(values)
        if op == "median":
            values.sort()
            mid = len(values) // 2
            return values[mid] if len(values) % 2 else (values[mid - 1] + values[mid]) / 2
        return min(values) if op == "min" else max(values)

    metric_name = f"{op}({table['columns'][mj]})" if mj is not None else op
    if groups:
        buckets = {}
        for r in rows:
            buckets.setdefault(tuple(str(r[g]) for g in groups), []).append(r)
        result = [(key, agg(subset), len(subset)) for key, subset in buckets.items()]
        direction = str(spec.get("sort", "desc")).lower()
        if direction in ("desc", "asc"):
            result.sort(key=lambda x: (x[1] is None, x[1] if isinstance(x[1], (int, float)) else 0),
                        reverse=direction == "desc")
        limit = max(1, min(int(spec.get("limit") or 25), 50))
        header = [table["columns"][g] for g in groups] + [metric_name, "rows"]
        body = [list(key) + [value, n] for key, value, n in result[:limit]]
    else:
        header, body = [metric_name, "rows matched"], [[agg(rows), len(rows)]]

    def fmt(v):
        if isinstance(v, float):
            return f"{v:,.2f}".rstrip("0").rstrip(".") if abs(v) < 1e15 else str(v)
        return str(v)

    md = "| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n"
    md += "\n".join("| " + " | ".join(fmt(c) for c in row) + " |" for row in body)
    return {"table": table["name"], "doc_id": spec["_meta"]["doc_id"], "doc_title": spec["_meta"]["title"],
            "filters": applied, "markdown": md, "rows_matched": len(rows)}
