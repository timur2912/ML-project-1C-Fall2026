"""Dataset generator, iteration 2.

Changes vs v1 (litetuning.datagen), motivated by v1 eval: the LoRA model learned the format but failed
the *selection* step (which records fall into the period/category).
  1. Selection is explicit and local: one line per record "#id date category amount — подходит/нет".
  2. Period bounds come from a tool (period_bounds), not from the model's head.
  3. unix_to_date is keyed by id, so no positional alignment of two lists is needed.
  4. Shorter lists (5-10 records) and a shorter system prompt; sum-tasks dominate the mix.

Sum trajectory:
  user -> assistant[period_bounds + unix_to_date] -> tool, tool
       -> assistant[per-record lines + calculator] -> tool -> assistant[final]
"""
from __future__ import annotations

import json
import random
from datetime import datetime, timedelta

from litetuning.datagen import (CATEGORIES, CATEGORY_RU, MONTH_RU, Expense, day_of, make_expenses,
                                monday_of, rand_amount, random_now, tool_call_msg, tool_msg, unroll,
                                write_jsonl, write_splits)
from litetuning.tools import TOOLS_V2 as TOOLS, calculator, fmt_num, period_bounds, unix_to_date

SYSTEM_PROMPT = (
    "Ты финансовый ассистент. Расходы даны списком JSON, поле ts — unix-время (UTC). "
    "Текущее время: {now_ts} (unix). Не считай даты и суммы в уме: границы периода бери из "
    "period_bounds, даты из unix_to_date, арифметику делай через calculator. "
    "Перед суммированием проверь каждую запись отдельно."
)


def system_prompt(now_ts: int) -> str:
    return SYSTEM_PROMPT.format(now_ts=now_ts)


def period_question(rng: random.Random, now: datetime):
    """Returns (question, period_name, category|None)."""
    cat = rng.choice([None, None, None] + list(CATEGORIES))
    cat_phrase = f" {CATEGORY_RU[cat]}" if cat else ""
    cat_en = f" on {cat}" if cat else ""
    kind = rng.choice(["last_week", "last_week", "this_week", "last_n_days", "today", "yesterday", "last_month"])
    if kind == "last_week":
        q = rng.choice([
            f"Просуммируй все расходы{cat_phrase} за прошлую неделю.",
            f"Сколько я потратил{cat_phrase} на прошлой неделе?",
            f"Сумма трат{cat_phrase} за предыдущую неделю?",
            f"How much did I spend{cat_en} last week?",
        ])
        period = "last_week"
    elif kind == "this_week":
        q = rng.choice([
            f"Сколько ушло{cat_phrase} на этой неделе?",
            f"Посчитай расходы{cat_phrase} за текущую неделю.",
            f"Total spending{cat_en} this week?",
        ])
        period = "this_week"
    elif kind == "last_n_days":
        n = rng.choice([3, 5, 7, 10, 14, 30])
        q = rng.choice([
            f"Сумма расходов{cat_phrase} за последние {n} дней?",
            f"Сколько я потратил{cat_phrase} за последние {n} дней, включая сегодня?",
            f"Sum my expenses{cat_en} for the last {n} days.",
        ])
        period = f"last_{n}_days"
    elif kind == "today":
        q = rng.choice([f"Сколько я потратил{cat_phrase} сегодня?", f"Расходы{cat_phrase} за сегодня?"])
        period = "today"
    elif kind == "yesterday":
        q = rng.choice([f"Сколько ушло{cat_phrase} вчера?", f"Посчитай вчерашние траты{cat_phrase}."])
        period = "yesterday"
    else:
        last_month = (now.replace(day=1) - timedelta(days=1)).month
        q = rng.choice([
            f"Сколько я потратил{cat_phrase} в {MONTH_RU[last_month - 1]}?",
            f"Сумма расходов{cat_phrase} за прошлый месяц?",
        ])
        period = "last_month"
    return q, period, cat


def multi_tool_call_msg(calls: list[tuple[str, dict]], text: str = "") -> dict:
    return {"role": "assistant", "content": text,
            "tool_calls": [{"type": "function", "function": {"name": n, "arguments": a}} for n, a in calls]}


def build_sum_example(rng: random.Random, now: datetime) -> dict:
    now_ts = int(now.timestamp())
    q, period, cat = period_question(rng, now)
    bounds = period_bounds(now_ts, period)
    start = datetime.strptime(bounds["start"], "%Y-%m-%d").replace(tzinfo=now.tzinfo)
    end = datetime.strptime(bounds["end"], "%Y-%m-%d").replace(tzinfo=now.tzinfo)

    n_items = rng.randint(5, 10)
    k = rng.choice([0, 1, 2, 2, 3, 3, 4, 5])
    expenses = make_expenses(rng, now, n_items, span_days=rng.choice([7, 14, 21, 40]),
                             forced=[(start, end, cat)] * min(k, n_items))

    user = "Список расходов:\n" + json.dumps([e.to_json() for e in expenses], ensure_ascii=False) + "\n\n" + q
    items = [{"id": e.id, "ts": e.ts} for e in expenses]
    dates = unix_to_date(items=items)

    lines = []
    matched: list[Expense] = []
    for e in expenses:
        d = dates[str(e.id)]
        in_period = start <= day_of(e.ts) <= end
        in_cat = cat is None or e.category == cat
        if in_period and in_cat:
            verdict = "подходит"
            matched.append(e)
        elif not in_period:
            verdict = "нет (вне периода)"
        else:
            verdict = "нет (другая категория)"
        lines.append(f"#{e.id} {d[:10]} {e.category} {fmt_num(e.amount)} — {verdict}")

    head = f"Период: с {bounds['start']} по {bounds['end']}" + (f", категория {cat}" if cat else "") + ".\n"
    check = head + "\n".join(lines)

    messages = [
        {"role": "system", "content": system_prompt(now_ts)},
        {"role": "user", "content": user},
        multi_tool_call_msg([("period_bounds", {"now_ts": now_ts, "period": period}),
                             ("unix_to_date", {"items": items})]),
        tool_msg("period_bounds", bounds),
        tool_msg("unix_to_date", dates),
    ]
    meta = {"type": "sum", "n_matched": len(matched), "matched_ids": [e.id for e in matched],
            "period": [bounds["start"], bounds["end"]], "period_name": period, "category": cat}

    if not matched:
        messages.append({"role": "assistant", "content": check + "\nПодходящих расходов нет. Сумма: 0."})
        meta.update(expected="0", tool_seq=["period_bounds", "unix_to_date"])
        return {"tools": TOOLS, "messages": messages, "meta": meta}
    if len(matched) == 1:
        total = fmt_num(matched[0].amount)
        messages.append({"role": "assistant",
                         "content": check + f"\nОдин подходящий расход (#{matched[0].id}), сумма: {total}."})
        meta.update(expected=total, tool_seq=["period_bounds", "unix_to_date"])
        return {"tools": TOOLS, "messages": messages, "meta": meta}

    expr = " + ".join(fmt_num(e.amount) for e in matched)
    result = calculator(expr)
    messages += [
        tool_call_msg("calculator", {"expression": expr},
                      text=check + f"\nПодходят: {', '.join('#' + str(e.id) for e in matched)}. Считаю сумму."),
        tool_msg("calculator", result),
        {"role": "assistant",
         "content": f"Сумма расходов за период {bounds['start']} — {bounds['end']}"
                    + (f" ({cat})" if cat else "") + f": {result}. Учтено записей: {len(matched)}."},
    ]
    meta.update(expected=result, tool_seq=["period_bounds", "unix_to_date", "calculator"])
    return {"tools": TOOLS, "messages": messages, "meta": meta}


def build_date_example(rng: random.Random, now: datetime) -> dict:
    k = rng.choice([1, 1, 1, 2, 3])
    ts_list = [int((now - timedelta(days=rng.randint(0, 2000), minutes=rng.randint(0, 1440))).timestamp())
               for _ in range(k)]
    items = [{"id": i + 1, "ts": ts} for i, ts in enumerate(ts_list)]
    dates = unix_to_date(items=items)
    if k == 1:
        q = rng.choice([
            f"Какая это дата: {ts_list[0]}?",
            f"Переведи {ts_list[0]} в человекочитаемый вид.",
            f"Что за день недели у timestamp {ts_list[0]}?",
            f"Convert unix time {ts_list[0]} to a date.",
        ])
        answer = f"{ts_list[0]} — это {dates['1']} (UTC)."
    else:
        q = rng.choice([
            "Переведи эти timestamps в даты: " + ", ".join(map(str, ts_list)),
            "Какие это даты? " + " ".join(map(str, ts_list)),
        ])
        answer = "\n".join(f"{t} — {dates[str(i + 1)]}" for i, t in enumerate(ts_list)) + "\n(UTC)"
    return {
        "tools": TOOLS,
        "messages": [
            {"role": "system", "content": system_prompt(int(now.timestamp()))},
            {"role": "user", "content": q},
            tool_call_msg("unix_to_date", {"items": items}),
            tool_msg("unix_to_date", dates),
            {"role": "assistant", "content": answer},
        ],
        "meta": {"type": "date", "expected": [dates[str(i + 1)] for i in range(k)], "tool_seq": ["unix_to_date"]},
    }


def build_calc_example(rng: random.Random, now: datetime) -> dict:
    from litetuning.datagen import build_calc_example as v1
    ex = v1(rng, now)
    ex["tools"] = TOOLS
    ex["messages"][0]["content"] = system_prompt(int(now.timestamp()))
    return ex


BUILDERS = [(build_sum_example, 0.8), (build_date_example, 0.1), (build_calc_example, 0.1)]


def generate(n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    builders, weights = zip(*BUILDERS)
    examples = [rng.choices(builders, weights)[0](rng, random_now(rng)) for _ in range(n)]
    rng.shuffle(examples)
    return examples


__all__ = ["generate", "unroll", "write_jsonl", "write_splits", "TOOLS"]
