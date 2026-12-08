import re
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

WEEKDAYS = ("понедельник", "вторник", "среду", "четверг", "пятницу", "субботу", "воскресенье")
MONTHS = "января февраля марта апреля мая июня июля августа сентября октября ноября декабря".split()
NUMBERS = {
    "один": 1,
    "два": 2,
    "две": 2,
    "три": 3,
    "четыре": 4,
    "пять": 5,
    "шесть": 6,
    "семь": 7,
    "восемь": 8,
    "девять": 9,
    "десять": 10,
}
INTENT = re.compile(r"\b(?:напомни(?:те)?|создай напоминание|поставь напоминание)\b", re.I)
DAY = (
    r"послезавтра|завтра|сегодня|через\s+неделю|"
    r"во?\s+(?:ближайш(?:ий|ую|ее)\s+)?(?:" + "|".join(WEEKDAYS) + r")|"
    r"\d{4}-\d{2}-\d{2}|\d{1,2}\s+(?:" + "|".join(MONTHS) + r")"
)
CLOCK = r"(?P<hour>\d{1,2})(?::(?P<minute>\d{2}))?(?![\d:])"
CLOCK_ONLY = CLOCK.replace("hour", "h").replace("minute", "m")
ABSOLUTE = re.compile(
    rf"\b(?P<day>{DAY})\s+(?:в\s+)?{CLOCK}\b|\bв\s+{CLOCK_ONLY}\b",
    re.I,
)
RELATIVE = re.compile(
    r"\bчерез\s+(?P<n>\d{1,3}|один|дв[ае]|три|четыре|пять|шесть|семь|восемь|девять|десять)"
    r"\s+(?P<unit>минут(?:у|ы)?|час(?:а|ов)?|день|дня|дней)\b",
    re.I,
)
IMPRECISE = re.compile(r"\b(?:утром|вечером|днём|днем|позже|сегодня|завтра)\b", re.I)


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


def calendar_date(text: str, today: date) -> date:
    text = " ".join(text.lower().split())
    if text in {"сегодня", "завтра", "послезавтра", "через неделю"}:
        return today + timedelta(
            days={"сегодня": 0, "завтра": 1, "послезавтра": 2, "через неделю": 7}[text]
        )
    if text.startswith(("в ", "во ")):
        offset = (WEEKDAYS.index(text.split()[-1]) - today.weekday()) % 7
        return today + timedelta(days=offset or 7)
    if "-" in text:
        return date.fromisoformat(text)
    day, month = text.split()
    return date(today.year, MONTHS.index(month) + 1, int(day))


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


def parse_reminder(
    source: str,
    now: datetime,
    timezone: ZoneInfo | None,
    draft: ParsedReminder | None = None,
) -> ParsedReminder | None:
    intent = INTENT.search(source)
    if intent is None and (draft is None or draft.remind_at is not None and draft.task is not None):
        return None
    if intent and re.search(r"\bне\s+$", source[: intent.start()], re.I):
        return None
    content = (
        source[: intent.start()] + " " + source[intent.end() :] if intent else source
    ).strip()
    candidates = sorted(
        [*ABSOLUTE.finditer(content), *RELATIVE.finditer(content)],
        key=lambda candidate: candidate.start(),
    )
    prior = draft if intent is None else None
    task = prior.task if prior else None
    if len(candidates) > 1:
        return ParsedReminder(task=task, issue="ambiguous")
    candidate = candidates[0] if candidates else None
    if candidate is not None:
        residual = f"{content[: candidate.start()]} {content[candidate.end() :]}"
    elif intent:
        # Keep the complete task when the vague time expression prefixes it.
        first = IMPRECISE.match(content)
        residual = content[first.end() :] if first else content
    else:
        residual = content if prior and prior.task is None else ""
    normalized = " ".join(residual.split()).strip(" \t,.:!?—-")
    if normalized and not (prior and prior.task):
        task = normalized
    if task and len(task) > 500:
        return ParsedReminder(issue="task")
    if candidate is None:
        if prior and prior.remind_at and task and prior.remind_at > now:
            return ParsedReminder(
                task,
                prior.remind_at.astimezone(timezone) if timezone else None,
                None if timezone else "timezone",
            )
        return ParsedReminder(task, issue="time")
    if timezone is None:
        return ParsedReminder(task, issue="timezone")
    try:
        local_now = now.astimezone(timezone)
        fields = candidate.groupdict()
        if "n" in fields:
            raw = fields["n"].lower()
            count = int(raw) if raw.isdecimal() else NUMBERS[raw]
            unit = fields["unit"].lower()
            minutes = count * (
                1 if unit.startswith("минут") else 60 if unit.startswith("час") else 1440
            )
            instant = (now.astimezone(UTC) + timedelta(minutes=minutes)).astimezone(timezone)
        else:
            day = fields["day"]
            calendar = calendar_date(day, local_now.date()) if day else local_now.date()
            clock = time(
                int(fields["hour"] or fields["h"]), int(fields["minute"] or fields["m"] or 0)
            )
            instant = unique_local(datetime.combine(calendar, clock), timezone)
        if instant.astimezone(UTC) <= now.astimezone(UTC):
            return ParsedReminder(task, issue="past")
        return ParsedReminder(task, instant, None if task else "task")
    except (ValueError, KeyError) as exc:
        return ParsedReminder(task, issue="dst" if str(exc) == "dst" else "ambiguous")
