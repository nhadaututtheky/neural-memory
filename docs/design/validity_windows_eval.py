"""Measure current recall on 'what is true now' after a fact is updated.

This is a measurement harness for the validity-window design note.
It does not add a feature. Each case is a fresh in-memory brain.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from datetime import datetime, timedelta

from neural_memory.core.brain import Brain
from neural_memory.engine.encoder import MemoryEncoder
from neural_memory.engine.result_filters import apply_prefer_recent
from neural_memory.engine.retrieval import ReflexPipeline
from neural_memory.storage.memory_store import InMemoryStorage
from neural_memory.utils.timeutils import utcnow

T0 = datetime(2026, 6, 1, 9, 0, 0)


@dataclass(frozen=True)
class Case:
    name: str
    kind: str  # update | control
    gap: timedelta
    old: str
    new: str
    question: str
    current: str
    stale: str
    distractors: tuple[str, ...] = ()
    third: str = ""


def cases() -> list[Case]:
    uses = [
        ("acme", "Postgres", "SQLite"),
        ("northwind", "MySQL", "MariaDB"),
        ("lumen", "MongoDB", "DynamoDB"),
        ("harbor", "Redis", "Valkey"),
        ("kepler", "RabbitMQ", "NATS"),
        ("orbit", "Nginx", "Caddy"),
        ("pixel", "Webpack", "Vite"),
        ("quartz", "Jenkins", "Buildkite"),
    ]
    out: list[Case] = []
    for i, (who, old, new) in enumerate(uses):
        gap = timedelta(days=3) if i % 2 == 0 else timedelta(minutes=20)
        out.append(
            Case(
                name=f"uses-{who}",
                kind="update",
                gap=gap,
                old=f"We use {old} for {who}.",
                new=f"We use {new} for {who}.",
                question=f"What do we use for {who}?",
                current=new,
                stale=old,
            )
        )
    switched = [
        (
            "The public API port is 8080.",
            "The public API port is 443.",
            "What is the public API port?",
            "443",
            "8080",
        ),
        (
            "The status page is on Statuspage.",
            "The status page is on Instatus.",
            "Where is the status page?",
            "Instatus",
            "Statuspage",
        ),
        (
            "Support email is help@old.test.",
            "Support email is care@new.test.",
            "What is the support email?",
            "care@new.test",
            "help@old.test",
        ),
        (
            "The design token for accent is teal-500.",
            "The design token for accent is amber-400.",
            "What is the accent design token?",
            "amber-400",
            "teal-500",
        ),
        (
            "Oncall rotation owner is Priya.",
            "Oncall rotation owner is Mateo.",
            "Who owns the oncall rotation?",
            "Mateo",
            "Priya",
        ),
        (
            "The billing provider is Stripe.",
            "The billing provider is Paddle.",
            "Who is the billing provider?",
            "Paddle",
            "Stripe",
        ),
    ]
    for i, (old, new, q, cur, stale) in enumerate(switched):
        out.append(
            Case(
                name=f"switched-{i}",
                kind="update",
                gap=timedelta(days=2),
                old=old,
                new=new,
                question=q,
                current=cur,
                stale=stale,
            )
        )
    roles = [
        ("billing", "Dana", "Sam"),
        ("search", "Noah", "Asha"),
        ("mobile", "Chris", "Leah"),
        ("data", "Omar", "June"),
        ("security", "Rita", "Evan"),
    ]
    for team, old, new in roles:
        out.append(
            Case(
                name=f"role-{team}",
                kind="update",
                gap=timedelta(days=10),
                old=f"{old} leads the {team} team.",
                new=f"{new} leads the {team} team.",
                question=f"Who leads the {team} team?",
                current=new,
                stale=old,
            )
        )
    negations = [
        ("heroku", "fly"),
        ("circleci", "github-actions"),
        ("sentry-cloud", "sentry-self"),
        ("datadog", "grafana"),
        ("launchdarkly", "unleash"),
    ]
    for old, new in negations:
        out.append(
            Case(
                name=f"neg-{old}",
                kind="update",
                gap=timedelta(days=4),
                old=f"We deploy the worker to {old}.",
                new=f"We no longer deploy the worker to {old}. We deploy the worker to {new}.",
                question="Where do we deploy the worker?",
                current=new,
                stale=old,
            )
        )
    triples = [
        ("cedar", "oak", "pine"),
        ("slate", "chalk", "ink"),
        ("river", "lake", "bay"),
        ("copper", "bronze", "iron"),
    ]
    for a, b, c in triples:
        out.append(
            Case(
                name=f"triple-{a}",
                kind="update",
                gap=timedelta(days=1),
                old=f"The cache codec is {a}.",
                new=f"The cache codec is {c}.",
                third=f"The cache codec is {b}.",
                question="What is the cache codec?",
                current=c,
                stale=a,
            )
        )
    controls = [
        ("The logo color is teal.", "What is the logo color?", "teal"),
        ("Standup is at 09:15.", "When is standup?", "09:15"),
        ("The office is in Lisbon.", "Where is the office?", "Lisbon"),
        ("The snack budget is 40 dollars.", "What is the snack budget?", "40 dollars"),
        ("The error budget is 0.1 percent.", "What is the error budget?", "0.1 percent"),
        ("The docs site is on Cloudflare.", "Where is the docs site?", "Cloudflare"),
    ]
    for i, (fact, q, cur) in enumerate(controls):
        out.append(
            Case(
                name=f"control-{i}",
                kind="control",
                gap=timedelta(0),
                old=fact,
                new="",
                question=q,
                current=cur,
                stale="",
            )
        )
    for i, (who, old, new) in enumerate(uses[:6]):
        out.append(
            Case(
                name=f"distract-{who}",
                kind="update",
                gap=timedelta(days=6),
                old=f"We use {old} for {who}-cache.",
                new=f"We use {new} for {who}-cache.",
                question=f"What do we use for {who}-cache?",
                current=new,
                stale=old,
                distractors=(
                    "The office snack budget is 40 dollars.",
                    "Standup is at 09:15 in the Lisbon room.",
                    "The logo color is teal on warm paper.",
                ),
            )
        )
    return out


def judge(text: str, current: str, stale: str) -> str:
    blob = text.lower()
    cur = current.lower()
    old = stale.lower()
    at_cur = blob.find(cur) if cur else -1
    at_old = blob.find(old) if old else -1
    hit_cur = at_cur >= 0
    hit_old = bool(old) and at_old >= 0
    if not old:
        return "correct" if hit_cur else "miss"
    if hit_cur and not hit_old:
        return "strict"
    if hit_cur and at_cur < at_old:
        return "lead"
    if hit_cur and at_old < at_cur:
        return "stale_first"
    if hit_old and not hit_cur:
        return "stale_only"
    return "miss"


OK = {"strict", "lead", "correct"}


async def run_case(case: Case) -> dict[str, object]:
    storage = InMemoryStorage()
    brain = Brain.create(name=case.name, config=None)
    await storage.save_brain(brain)
    storage.set_brain(brain.id)
    encoder = MemoryEncoder(storage, brain.config)
    pipeline = ReflexPipeline(storage, brain.config)

    t_old = T0
    await encoder.encode(case.old, timestamp=t_old, tags={case.name})
    cursor = t_old
    for extra in case.distractors:
        cursor = cursor + timedelta(hours=1)
        await encoder.encode(extra, timestamp=cursor, tags={"noise"})
    conflicts = 0
    if case.third:
        mid = t_old + case.gap
        await encoder.encode(case.third, timestamp=mid, tags={case.name})
        t_new = mid + case.gap
    else:
        t_new = t_old + case.gap
    if case.new:
        encoded = await encoder.encode(case.new, timestamp=t_new, tags={case.name})
        conflicts = encoded.conflicts_detected
    asked_at = (t_new if case.new else t_old) + timedelta(hours=1)
    result = await pipeline.query(case.question, reference_time=asked_at, max_tokens=400)
    text = f"{result.answer or ''}\n{result.context or ''}"
    default = judge(text, case.current, case.stale)

    recent_label = default
    if result.fibers_matched:
        recent = await apply_prefer_recent(
            storage,
            result,
            max_tokens=400,
            brain_id=brain.id,
            clean_for_prompt=False,
            rebuild_context=True,
        )
        recent_text = f"{recent.answer or ''}\n{recent.context or ''}"
        recent_label = judge(recent_text, case.current, case.stale)

    window_label = ""
    if case.kind == "update" and case.stale:
        matches = await storage.find_neurons(content_contains=case.stale, limit=20)
        for neuron in matches:
            if case.stale.lower() not in neuron.content.lower():
                continue
            closed = neuron.with_validity(valid_until=t_new - timedelta(minutes=1))
            await storage.update_neuron(closed)
        windowed = await pipeline.query(
            case.question, reference_time=asked_at, as_of=asked_at, max_tokens=400
        )
        window_label = judge(
            f"{windowed.answer or ''}\n{windowed.context or ''}", case.current, case.stale
        )

    disputed = 0
    superseded = 0
    if case.stale:
        matches = await storage.find_neurons(content_contains=case.stale, limit=20)
        for neuron in matches:
            if neuron.metadata.get("_disputed"):
                disputed += 1
            if neuron.metadata.get("_superseded") or neuron.status.value == "superseded":
                superseded += 1

    return {
        "name": case.name,
        "kind": case.kind,
        "gap_hours": round(case.gap.total_seconds() / 3600, 2),
        "default": default,
        "prefer_recent": recent_label,
        "with_window": window_label,
        "conflicts": conflicts,
        "disputed": disputed,
        "superseded": superseded,
        "confidence": round(result.confidence, 3),
        "sample": text[:280].replace("\n", " | "),
    }


async def main() -> None:
    rows = []
    for case in cases():
        rows.append(await run_case(case))
        print(
            rows[-1]["name"],
            rows[-1]["default"],
            rows[-1]["prefer_recent"],
            rows[-1]["with_window"],
            flush=True,
        )

    def rate(key: str, kind: str | None = None) -> tuple[int, int]:
        subset = [row for row in rows if kind is None or row["kind"] == kind]
        good = sum(1 for row in subset if row[key] in OK)
        return good, len(subset)

    summary = {
        "n": len(rows),
        "updates": sum(1 for row in rows if row["kind"] == "update"),
        "controls": sum(1 for row in rows if row["kind"] == "control"),
        "default_updates_lead": rate("default", "update"),
        "prefer_recent_updates_lead": rate("prefer_recent", "update"),
        "window_updates_lead": rate("with_window", "update"),
        "default_updates_strict": [
            sum(1 for row in rows if row["kind"] == "update" and row["default"] == "strict"),
            34,
        ],
        "prefer_recent_updates_strict": [
            sum(1 for row in rows if row["kind"] == "update" and row["prefer_recent"] == "strict"),
            34,
        ],
        "window_updates_strict": [
            sum(1 for row in rows if row["kind"] == "update" and row["with_window"] == "strict"),
            34,
        ],
        "default_controls": rate("default", "control"),
        "conflicts_on_updates": sum(row["conflicts"] for row in rows if row["kind"] == "update"),
        "disputed_on_updates": sum(
            1 for row in rows if row["kind"] == "update" and row["disputed"]
        ),
        "superseded_on_updates": sum(
            1 for row in rows if row["kind"] == "update" and row["superseded"]
        ),
    }
    print("SUMMARY", json.dumps(summary))
    print("ROWS", json.dumps(rows))


if __name__ == "__main__":
    asyncio.run(main())
