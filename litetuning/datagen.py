"""Synthetic dataset generator: expenses with unix timestamps + tool-calling trajectories.

Each full example (test split) looks like:
  {"tools": [...], "messages": [system, user, assistant(tool_call), tool, ..., assistant(final)],
   "meta": {"type": "sum"|"date"|"calc", "expected": ..., "n_matched": int, "tool_seq": [...]}}

For training, trajectories are *unrolled*: one example per assistant turn (prefix of the dialogue up to
and including that turn), because mlx-lm's --mask-prompt computes the loss only on the last message.

Tool outputs inside the dataset are produced by the same functions that serve as real tools
(see litetuning.tools), so the data is exact by construction.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from litetuning.tools import TOOLS_V1 as TOOLS, calculator, fmt_num, unix_to_date

CATEGORIES = {
    "food": ["Пятёрочка", "Перекрёсток", "ВкусВилл", "Магнит", "Lidl", "Whole Foods"],
    "transport": ["Яндекс Такси", "Метро", "Uber", "Бензин", "Каршеринг"],
    "coffee": ["Кофемания", "Surf Coffee", "Starbucks", "Cofix"],
    "entertainment": ["Кино", "Steam", "Netflix", "Концерт"],
    "health": ["Аптека", "Стоматолог", "Спортзал"],
    "home": ["Леруа Мерлен", "IKEA", "Коммуналка", "Интернет"],
}

CATEGORY_RU = {
    "food": "на еду",
    "transport": "на транспорт",
    "coffee": "на кофе",
    "entertainment": "на развлечения",
    "health": "на здоровье",
    "home": "на дом",
}

MONTH_RU = ["январе", "феврале", "марте", "апреле", "мае", "июне", "июле", "августе",
            "сентябре", "октябре", "ноябре", "декабре"]

SYSTEM_PROMPT = (
    "Ты финансовый ассистент. Тебе дан список расходов пользователя в JSON; поле ts — "
    "unix-время в секундах (UTC). Текущее время: {now_ts} (unix). "
    "Ты не умеешь считать даты и суммы в уме: для перевода времени вызывай unix_to_date, "
    "для арифметики — calculator. Неделя начинается в понедельник; «прошлая неделя» — "
    "последняя полная неделя с понедельника по воскресенье до текущей. Даты сравнивай по дню (UTC)."
)


def system_prompt(now_ts: int) -> str:
    return SYSTEM_PROMPT.format(now_ts=now_ts)


# ----------------------------------------------------------------------------- expenses


@dataclass
class Expense:
    id: int
    ts: int
    amount: float
    category: str
    merchant: str

    def to_json(self) -> dict:
        return {"id": self.id, "ts": self.ts, "amount": self.amount,
                "category": self.category, "merchant": self.merchant}


def rand_amount(rng: random.Random) -> float:
    style = rng.random()
    if style < 0.5:
        return float(rng.randint(50, 5000))
    if style < 0.8:
        return round(rng.uniform(50, 3000), 2)
    return round(rng.uniform(10, 300), 1)


def _expense(rng: random.Random, d: datetime, cat: str | None = None) -> Expense:
    cat = cat or rng.choice(list(CATEGORIES))
    return Expense(id=0, ts=int(d.timestamp()), amount=rand_amount(rng),
                   category=cat, merchant=rng.choice(CATEGORIES[cat]))


def make_expenses(rng: random.Random, now: datetime, n: int, span_days: int,
                  forced: list[tuple[datetime, datetime, str | None]] = ()) -> list[Expense]:
    """n random expenses in [now - span_days, now]; `forced` entries (start_day, end_day, cat)
    guarantee an expense inside that window and category so that questions have matches."""
    items = []
    for start, end, cat in forced:
        day = start + timedelta(days=rng.randint(0, (end - start).days))
        d = day + timedelta(hours=rng.randint(0, 23), minutes=rng.randint(0, 59))
        if d > now:
            d = now - timedelta(minutes=rng.randint(1, 120))
        items.append(_expense(rng, d, cat))
    for _ in range(n - len(items)):
        delta = timedelta(days=rng.randint(0, span_days), hours=rng.randint(0, 23),
                          minutes=rng.randint(0, 59))
        items.append(_expense(rng, now - delta))
    items.sort(key=lambda e: e.ts)
    for i, e in enumerate(items):
        e.id = i + 1
    return items


# ----------------------------------------------------------------------------- questions


def monday_of(d: datetime) -> datetime:
    d0 = d.replace(hour=0, minute=0, second=0, microsecond=0)
    return d0 - timedelta(days=d0.weekday())


def day_of(ts: int) -> datetime:
    return datetime.fromtimestamp(ts, tz=timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)


def period_question(rng: random.Random, now: datetime):
    """Returns (question, start_day, end_day, category|None, period_desc)."""
    cat = rng.choice([None, None, None] + list(CATEGORIES))
    cat_phrase = f" {CATEGORY_RU[cat]}" if cat else ""
    cat_en = f" on {cat}" if cat else ""
    today = now.replace(hour=0, minute=0, second=0, microsecond=0)
    kind = rng.choice(["last_week", "last_week", "this_week", "last_n_days", "today", "yesterday", "month"])

    if kind == "last_week":
        start = monday_of(now) - timedelta(days=7)
        end = start + timedelta(days=6)
        q = rng.choice([
            f"Просуммируй все расходы{cat_phrase} за прошлую неделю.",
            f"Сколько я потратил{cat_phrase} на прошлой неделе?",
            f"Сумма трат{cat_phrase} за предыдущую неделю?",
            f"How much did I spend{cat_en} last week?",
        ])
        desc = "прошлая неделя"
    elif kind == "this_week":
        start, end = monday_of(now), today
        q = rng.choice([
            f"Сколько ушло{cat_phrase} на этой неделе?",
            f"Посчитай расходы{cat_phrase} за текущую неделю.",
            f"Total spending{cat_en} this week?",
        ])
        desc = "текущая неделя"
    elif kind == "last_n_days":
        n = rng.choice([3, 5, 7, 10, 14, 30])
        start, end = today - timedelta(days=n - 1), today
        q = rng.choice([
            f"Сумма расходов{cat_phrase} за последние {n} дней?",
            f"Сколько я потратил{cat_phrase} за последние {n} дней, включая сегодня?",
            f"Sum my expenses{cat_en} for the last {n} days.",
        ])
        desc = f"последние {n} дней"
    elif kind == "today":
        start = end = today
        q = rng.choice([f"Сколько я потратил{cat_phrase} сегодня?", f"Расходы{cat_phrase} за сегодня?"])
        desc = "сегодня"
    elif kind == "yesterday":
        start = end = today - timedelta(days=1)
        q = rng.choice([f"Сколько ушло{cat_phrase} вчера?", f"Посчитай вчерашние траты{cat_phrase}."])
        desc = "вчера"
    else:
        first_this = today.replace(day=1)
        end = first_this - timedelta(days=1)
        start = end.replace(day=1)
        q = rng.choice([
            f"Сколько я потратил{cat_phrase} в {MONTH_RU[start.month - 1]}?",
            f"Сумма расходов{cat_phrase} за прошлый месяц?",
        ])
        desc = f"прошлый месяц ({start:%Y-%m})"
    return q, start, end, cat, desc


# ----------------------------------------------------------------------------- trajectories


def tool_call_msg(name: str, args: dict, text: str = "") -> dict:
    return {"role": "assistant", "content": text,
            "tool_calls": [{"type": "function", "function": {"name": name, "arguments": args}}]}


def tool_msg(name: str, result) -> dict:
    return {"role": "tool", "name": name, "content": json.dumps(result, ensure_ascii=False)}


def build_sum_example(rng: random.Random, now: datetime) -> dict:
    q, start, end, cat, desc = period_question(rng, now)
    n_items = rng.randint(6, 16)
    k = rng.choice([0, 1, 2, 2, 3, 3, 4, 5, 6])  # guaranteed matches; 0/1 are edge cases
    expenses = make_expenses(rng, now, n_items, span_days=rng.choice([7, 14, 21, 40]),
                             forced=[(start, end, cat)] * k)

    user = "Список расходов:\n" + json.dumps([e.to_json() for e in expenses], ensure_ascii=False) + "\n\n" + q
    ts_list = [int(now.timestamp())] + [e.ts for e in expenses]
    dates = unix_to_date(ts_list)
    matched = [e for e in expenses
               if start <= day_of(e.ts) <= end and (cat is None or e.category == cat)]

    reasoning = (f"Сейчас {dates[0]}. Период «{desc}»: с {start:%Y-%m-%d} по {end:%Y-%m-%d}"
                 + (f", категория {cat}" if cat else "") + ". ")
    messages = [
        {"role": "system", "content": system_prompt(int(now.timestamp()))},
        {"role": "user", "content": user},
        tool_call_msg("unix_to_date", {"timestamps": ts_list}),
        tool_msg("unix_to_date", dates),
    ]
    meta = {"type": "sum", "n_matched": len(matched), "matched_ids": [e.id for e in matched],
            "period": [f"{start:%Y-%m-%d}", f"{end:%Y-%m-%d}"], "category": cat}

    if not matched:
        messages.append({"role": "assistant", "content": reasoning + "Подходящих расходов нет. Сумма: 0."})
        meta.update(expected="0", tool_seq=["unix_to_date"])
        return {"tools": TOOLS, "messages": messages, "meta": meta}

    ids = ", ".join(f"#{e.id} ({dates[e.id]}, {fmt_num(e.amount)})" for e in matched)
    if len(matched) == 1:
        total = fmt_num(matched[0].amount)
        messages.append({"role": "assistant",
                         "content": reasoning + f"Подходит: {ids}. Один расход, сумма: {total}."})
        meta.update(expected=total, tool_seq=["unix_to_date"])
        return {"tools": TOOLS, "messages": messages, "meta": meta}

    expr = " + ".join(fmt_num(e.amount) for e in matched)
    result = calculator(expr)
    messages += [
        tool_call_msg("calculator", {"expression": expr}, text=reasoning + f"Подходят: {ids}. Считаю сумму."),
        tool_msg("calculator", result),
        {"role": "assistant",
         "content": f"Расходы за период «{desc}»" + (f" ({cat})" if cat else "")
                    + f": {result}. Учтено записей: {len(matched)}."},
    ]
    meta.update(expected=result, tool_seq=["unix_to_date", "calculator"])
    return {"tools": TOOLS, "messages": messages, "meta": meta}


def build_date_example(rng: random.Random, now: datetime) -> dict:
    k = rng.choice([1, 1, 1, 2, 3])
    ts_list = [int((now - timedelta(days=rng.randint(0, 2000), minutes=rng.randint(0, 1440))).timestamp())
               for _ in range(k)]
    dates = unix_to_date(ts_list)
    if k == 1:
        q = rng.choice([
            f"Какая это дата: {ts_list[0]}?",
            f"Переведи {ts_list[0]} в человекочитаемый вид.",
            f"Что за день недели у timestamp {ts_list[0]}?",
            f"Convert unix time {ts_list[0]} to a date.",
        ])
        answer = f"{ts_list[0]} — это {dates[0]} (UTC)."
    else:
        q = rng.choice([
            "Переведи эти timestamps в даты: " + ", ".join(map(str, ts_list)),
            "Какие это даты? " + " ".join(map(str, ts_list)),
        ])
        answer = "\n".join(f"{t} — {d}" for t, d in zip(ts_list, dates)) + "\n(UTC)"
    return {
        "tools": TOOLS,
        "messages": [
            {"role": "system", "content": system_prompt(int(now.timestamp()))},
            {"role": "user", "content": q},
            tool_call_msg("unix_to_date", {"timestamps": ts_list}),
            tool_msg("unix_to_date", dates),
            {"role": "assistant", "content": answer},
        ],
        "meta": {"type": "date", "expected": dates, "tool_seq": ["unix_to_date"]},
    }


def build_calc_example(rng: random.Random, now: datetime) -> dict:
    kind = rng.choice(["sum", "sum", "mul", "div", "mixed"])
    if kind == "sum":
        nums = [fmt_num(rand_amount(rng)) for _ in range(rng.randint(2, 6))]
        expr = " + ".join(nums)
        q = rng.choice([f"Сложи {', '.join(nums)}", f"Сколько будет {expr}?", f"{expr} = ?"])
    elif kind == "mul":
        a, b = rng.randint(2, 999), rng.randint(2, 99)
        expr = f"{a} * {b}"
        q = rng.choice([f"Умножь {a} на {b}", f"Сколько будет {a} × {b}?"])
    elif kind == "div":
        a, b = rng.randint(100, 99999), rng.randint(2, 50)
        expr = f"{a} / {b}"
        q = rng.choice([f"Раздели {a} на {b}", f"{a} / {b} = ?"])
    else:
        a, b, c = rng.randint(10, 999), rng.randint(2, 99), rng.randint(1, 500)
        expr = f"({a} + {b}) * {c}"
        q = f"Посчитай ({a} + {b}) * {c}"
    result = calculator(expr)
    return {
        "tools": TOOLS,
        "messages": [
            {"role": "system", "content": system_prompt(int(now.timestamp()))},
            {"role": "user", "content": q},
            tool_call_msg("calculator", {"expression": expr}),
            tool_msg("calculator", result),
            {"role": "assistant", "content": f"{expr} = {result}"},
        ],
        "meta": {"type": "calc", "expected": result, "tool_seq": ["calculator"]},
    }


BUILDERS = [(build_sum_example, 0.6), (build_date_example, 0.2), (build_calc_example, 0.2)]


def random_now(rng: random.Random) -> datetime:
    base = datetime(2022, 1, 1, tzinfo=timezone.utc)
    return base + timedelta(days=rng.randint(0, 5 * 365), hours=rng.randint(6, 23), minutes=rng.randint(0, 59))


def generate(n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    builders, weights = zip(*BUILDERS)
    examples = [rng.choices(builders, weights)[0](rng, random_now(rng)) for _ in range(n)]
    rng.shuffle(examples)
    return examples


def unroll(example: dict) -> list[dict]:
    """One training example per assistant turn: dialogue prefix ending with that turn."""
    msgs = example["messages"]
    return [{"tools": example["tools"], "messages": msgs[: i + 1]}
            for i, m in enumerate(msgs) if m["role"] == "assistant"]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_splits(out: Path, examples: list[dict], valid_frac: float, test_frac: float) -> dict[str, int]:
    n = len(examples)
    n_test, n_valid = int(n * test_frac), int(n * valid_frac)
    test = examples[:n_test]
    valid = examples[n_test:n_test + n_valid]
    train = examples[n_test + n_valid:]
    train_u = [u for ex in train for u in unroll(ex)]
    valid_u = [u for ex in valid for u in unroll(ex)]
    write_jsonl(out / "train.jsonl", train_u)
    write_jsonl(out / "valid.jsonl", valid_u)
    write_jsonl(out / "test.jsonl", test)
    return {"train_trajectories": len(train), "train_unrolled": len(train_u),
            "valid_trajectories": len(valid), "valid_unrolled": len(valid_u), "test": len(test)}
