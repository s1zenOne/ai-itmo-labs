from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Annotated, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import Field, NaiveDatetime

from app.tool_contracts import Contract, ReminderArgs


@dataclass(frozen=True)
class ParsedReminder:
    task: str | None = None
    remind_at: datetime | None = None
    issue: str | None = None


def zone(name: str) -> ZoneInfo:
    if name != "UTC" and "/" not in name:
        raise ValueError("timezone")
    if len(name) > 100 or name.startswith(("posix/", "right/")):
        raise ValueError("timezone")
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError):
        raise ValueError("timezone") from None


def unique_local(local: datetime, timezone: ZoneInfo) -> datetime:
    candidates = {}
    for fold in (0, 1):
        instant = local.replace(tzinfo=timezone, fold=fold)
        utc = instant.astimezone(UTC)
        if utc.astimezone(timezone).replace(tzinfo=None) == local:
            candidates[utc] = instant
    if len(candidates) != 1:
        raise ValueError("dst")
    return next(iter(candidates.values()))


class ReminderCheck(Contract):
    kind: Literal["new", "followup", "ambiguous", "none"]
    request: str = ""
    when: str = ""
    local_time: NaiveDatetime | None = None
    delay_minutes: Annotated[int, Field(gt=0)] | None = None


def original_task(source: str, check: ReminderCheck, draft: ParsedReminder | None) -> str | None:
    # Remove only literal, non-overlapping quotes supplied by the independent check.
    if check.kind == "new" and not check.request.strip():
        raise ValueError("intent")
    if check.kind == "followup" and not draft:
        raise ValueError("intent")
    spans = []
    for quote in (check.request, check.when):
        if not quote:
            continue
        if not quote.strip() or source.count(quote) != 1:
            raise ValueError("unverified")
        start = source.index(quote)
        spans.append((start, start + len(quote)))
    remainder = source
    boundary = len(source)
    for start, end in sorted(spans, reverse=True):
        if end > boundary:
            raise ValueError("unverified")
        remainder = remainder[:start] + " " + remainder[end:]
        boundary = start
    task = " ".join(remainder.split()).strip(" ,.:!?—-")
    if draft and draft.task:
        if task and task != draft.task:
            raise ValueError("unverified")
        return draft.task
    if len(task) > 500:
        raise ValueError("task")
    return task or None


def check_reminder(
    source: str,
    check: ReminderCheck,
    proposed: ReminderArgs | None,
    now: datetime,
    timezone: ZoneInfo | None,
    draft: ParsedReminder | None = None,
) -> ParsedReminder:
    if check.kind == "none":
        return ParsedReminder(issue="intent")
    if check.kind == "ambiguous":
        return ParsedReminder(issue="ambiguous")
    prior = draft if check.kind == "followup" else None
    try:
        task = original_task(source, check, prior)
        if timezone is None:
            return ParsedReminder(task, issue="timezone")
        if check.delay_minutes is not None and check.local_time is not None:
            return ParsedReminder(task, issue="ambiguous")
        if check.delay_minutes is not None or check.local_time is not None:
            if not check.when:
                return ParsedReminder(issue="unverified")
            if check.delay_minutes is not None:
                due = now.astimezone(UTC) + timedelta(minutes=check.delay_minutes)
                instant = due.astimezone(timezone)
            else:
                instant = unique_local(check.local_time, timezone)
        elif prior and prior.remind_at and not check.when:
            instant = prior.remind_at.astimezone(timezone)
        else:
            return ParsedReminder(task, issue="time")
        if instant.astimezone(UTC) <= now.astimezone(UTC):
            return ParsedReminder(task, issue="past")
        if task is None:
            return ParsedReminder(remind_at=instant, issue="task")
        if proposed is None:
            return ParsedReminder(issue="unverified")
        candidate = datetime.fromisoformat(proposed.remind_at)
        # Relative requests are anchored to the trusted clock, including its seconds.
        if check.delay_minutes is not None:
            candidate = candidate.replace(second=instant.second, microsecond=instant.microsecond)
        if (
            proposed.text != task
            or candidate.utcoffset() != instant.utcoffset()
            or candidate.replace(tzinfo=None) != instant.replace(tzinfo=None)
        ):
            return ParsedReminder(issue="unverified")
        return ParsedReminder(task, instant)
    except OverflowError:
        return ParsedReminder(issue="ambiguous")
    except ValueError as exc:
        return ParsedReminder(issue=str(exc))
