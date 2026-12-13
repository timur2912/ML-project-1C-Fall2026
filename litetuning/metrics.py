"""Scoring of agent episodes against dataset meta."""
from __future__ import annotations

import re
from collections import defaultdict

NUM_RE = re.compile(r"-?\d+(?:[.,]\d+)?")


def _numbers(text: str) -> set[str]:
    out = set()
    for m in NUM_RE.findall(text.replace(" ", "").replace(" ", " ")):
        try:
            v = round(float(m.replace(",", ".")), 2)
            out.add(str(int(v)) if v == int(v) else f"{v:.2f}".rstrip("0").rstrip("."))
        except ValueError:
            pass
    return out


MONTHS_EN = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
             "October", "November", "December"]
MONTHS_RU = ["января", "февраля", "марта", "апреля", "мая", "июня", "июля", "августа", "сентября",
             "октября", "ноября", "декабря"]


def date_variants(date_str: str) -> list[str]:
    """'2020-09-26 12:14 (Saturday)' -> common renderings of the calendar date (time not required)."""
    y, m, d = date_str[:10].split("-")
    mi, di = int(m), int(d)
    return [
        f"{y}-{m}-{d}", f"{d}.{m}.{y}", f"{d}/{m}/{y}", f"{m}/{d}/{y}",
        f"{MONTHS_EN[mi - 1]} {di}, {y}", f"{di} {MONTHS_EN[mi - 1]} {y}",
        f"{di} {MONTHS_RU[mi - 1]} {y}",
    ]


def answer_correct(final_answer: str, meta: dict) -> bool:
    if not final_answer:
        return False
    if meta["type"] == "date":
        # lenient on format: the calendar date must appear in any common rendering
        return all(any(v in final_answer for v in date_variants(d)) for d in meta["expected"])
    return meta["expected"] in _numbers(final_answer)


def score(episode: dict, meta: dict) -> dict:
    names = [c["name"] for c in episode["calls"]]
    n_calls = len(episode["calls"]) + episode["parse_errors"]
    ok_calls = sum(1 for c in episode["calls"] if c["ok"])
    needs_calc = meta["type"] == "sum" and meta.get("n_matched", 0) >= 2
    return {
        "type": meta["type"],
        "answer_acc": answer_correct(episode["final_answer"], meta),
        "tool_seq_acc": names == meta["tool_seq"],
        "finished": episode["finished"],
        "valid_calls": ok_calls,
        "total_calls": n_calls,
        "calc_needed": needs_calc,
        "calc_used": needs_calc and "calculator" in names,
        "turns": episode["turns"],
        "gen_tokens": episode["gen_tokens"],
    }


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _agg(rows: list[dict]) -> dict:
    needs = [r for r in rows if r["calc_needed"]]
    total_calls = sum(r["total_calls"] for r in rows)
    return {
        "n": len(rows),
        "answer_acc": _mean([r["answer_acc"] for r in rows]),
        "tool_seq_acc": _mean([r["tool_seq_acc"] for r in rows]),
        "valid_call_rate": (sum(r["valid_calls"] for r in rows) / total_calls) if total_calls else 0.0,
        "calc_when_needed": _mean([r["calc_used"] for r in needs]) if needs else None,
        "finished_rate": _mean([r["finished"] for r in rows]),
        "avg_turns": _mean([r["turns"] for r in rows]),
        "avg_gen_tokens": _mean([r["gen_tokens"] for r in rows]),
    }


def aggregate(rows: list[dict]) -> dict:
    by_type = defaultdict(list)
    for r in rows:
        by_type[r["type"]].append(r)
    return {"overall": _agg(rows), "by_type": {t: _agg(v) for t, v in sorted(by_type.items())}}
