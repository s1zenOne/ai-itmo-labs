from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

WEEKDAYS = ("понедельник", "вторник", "среду", "четверг", "пятницу", "субботу", "воскресенье")
MONTHS = "января февраля марта апреля мая июня июля августа сентября октября ноября декабря".split()
DAY_OFFSETS = {"сегодня": 0, "завтра": 1, "послезавтра": 2, "через неделю": 7}
NEAREST = {"ближайший", "ближайшую", "ближайшее"}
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
UNIT_MINUTES = {
    "минуту": 1,
    "минуты": 1,
    "минут": 1,
    "час": 60,
    "часа": 60,
    "часов": 60,
    "день": 1440,
    "дня": 1440,
    "дней": 1440,
}
IMPRECISE = {"утром", "вечером", "днём", "днем", "позже", "сегодня", "завтра"}
SEPARATORS = str.maketrans({char: " " for char in '.,!?;()[]{}«»“”"—…'})


@dataclass(frozen=True)
class ParsedReminder:
    task: str | None = None
    remind_at: datetime | None = None
    issue: str | None = None


@dataclass(frozen=True)
class Word:
    text: str
    start: int
    end: int


@dataclass(frozen=True)
class Deadline:
    start: int
    end: int
    day: str = ""
    clock: str = ""
    delay: timedelta | None = None


def words_in(text: str) -> list[Word]:
    normalized = text.translate(SEPARATORS)
    words = []
    end = 0
    for word in normalized.split():
        start = normalized.index(word, end)
        end = start + len(word)
        words.append(Word(word.casefold(), start, end))
    return words


def zone(name: str) -> ZoneInfo:
    if name != "UTC" and "/" not in name:
        raise ValueError("timezone")
    if len(name) > 100 or name.startswith(("posix/", "right/")):
        raise ValueError("timezone")
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError):
        raise ValueError("timezone") from None


def word_at(words: list[Word], index: int) -> str:
    return words[index].text if 0 <= index < len(words) else ""


def digits(value: str, min_length: int, max_length: int) -> bool:
    return min_length <= len(value) <= max_length and value.isascii() and value.isdigit()


def day_phrase(words: list[Word], index: int, *, numeric: bool = True) -> tuple[str, int]:
    word = word_at(words, index)
    following = word_at(words, index + 1)
    if word in DAY_OFFSETS:
        return word, index + 1
    if (word, following) == ("через", "неделю"):
        return "через неделю", index + 2
    if word in {"в", "во"}:
        weekday_index = index + (2 if following in NEAREST else 1)
        weekday = word_at(words, weekday_index)
        if weekday in WEEKDAYS:
            return f"в {weekday}", weekday_index + 1
    if numeric:
        if digits(word, 1, 2) and following in MONTHS:
            return f"{word} {following}", index + 2
        if len(word) == 10 and word[4] == word[7] == "-":
            return word, index + 1
    return "", index


def calendar_date(text: str, today: date) -> date:
    if text in DAY_OFFSETS:
        return today + timedelta(days=DAY_OFFSETS[text])
    if text.startswith("в "):
        offset = (WEEKDAYS.index(text.split()[-1]) - today.weekday()) % 7
        return today + timedelta(days=offset or 7)
    if "-" in text:
        return date.fromisoformat(text)
    day, month = text.split()
    return date(today.year, MONTHS.index(month) + 1, int(day))


def stated_schedule_date(source: str, today: date) -> date | None:
    words = words_in(source)
    dates = set()
    index = 0
    while index < len(words):
        phrase, end = day_phrase(words, index, numeric=False)
        if phrase:
            dates.add(calendar_date(phrase, today))
        index = max(index + 1, end)
    if len(dates) > 1:
        raise ValueError("ambiguous")
    return next(iter(dates), None)


def reminder_intent(words: list[Word]) -> tuple[int, int] | None:
    for index, word in enumerate(words):
        token = word.text.rstrip(":")
        if token in {"напомни", "напомните"}:
            return index, index + 1
        if (
            token in {"создай", "поставь"}
            and word_at(words, index + 1).rstrip(":") == "напоминание"
        ):
            return index, index + 2
    return None


def find_deadlines(words: list[Word]) -> list[Deadline]:
    deadlines = []
    index = 0
    while index < len(words):
        first = word_at(words, index)
        following = word_at(words, index + 1)
        unit = UNIT_MINUTES.get(word_at(words, index + 2))
        if first == "через" and unit is not None:
            count = int(following) if digits(following, 1, 3) else NUMBERS.get(following)
            if count is not None:
                deadlines.append(Deadline(index, index + 3, delay=timedelta(minutes=count * unit)))
                index += 3
                continue

        day, end = day_phrase(words, index)
        if word_at(words, end) == "в":
            end += 1
        if end > index:
            clock = word_at(words, end)
            hour, colon, minute = clock.partition(":")
            if digits(hour, 1, 2) and (not colon or digits(minute, 2, 2)):
                qualifier = word_at(words, end + 1)
                if qualifier in {"утра", "дня", "вечера", "ночи", "am", "pm"}:
                    clock = ""
                deadlines.append(Deadline(index, end + 1, day=day, clock=clock))
                index = end + 1
                continue
        index += 1
    return deadlines


def has_reminder_time(source: str) -> bool:
    return bool(find_deadlines(words_in(source)))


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
    intent_words = words_in(source)
    intent = reminder_intent(intent_words)
    if intent is None and (draft is None or draft.remind_at is not None and draft.task is not None):
        return None
    content = source
    if intent is not None:
        start, end = intent
        if word_at(intent_words, start - 1) == "не":
            return None
        content = f"{source[: intent_words[start].start]} {source[intent_words[end - 1].end :]}"
    content = content.strip()
    words = words_in(content)
    candidates = find_deadlines(words)
    prior = draft if intent is None else None
    task = prior.task if prior else None
    if len(candidates) > 1:
        return ParsedReminder(task=task, issue="ambiguous")
    candidate = candidates[0] if candidates else None
    if candidate is not None:
        residual = (
            f"{content[: words[candidate.start].start]} {content[words[candidate.end - 1].end :]}"
        )
    elif intent:
        residual = content[words[0].end :] if word_at(words, 0) in IMPRECISE else content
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
        if candidate.delay is not None:
            instant = (now.astimezone(UTC) + candidate.delay).astimezone(timezone)
        else:
            local_day = now.astimezone(timezone).date()
            day = calendar_date(candidate.day, local_day) if candidate.day else local_day
            hour, _, minute = candidate.clock.partition(":")
            instant = unique_local(
                datetime.combine(day, time(int(hour), int(minute or 0))), timezone
            )
        if instant.astimezone(UTC) <= now.astimezone(UTC):
            return ParsedReminder(task, issue="past")
        return ParsedReminder(task, instant, None if task else "task")
    except (ValueError, OverflowError) as exc:
        return ParsedReminder(task, issue="dst" if str(exc) == "dst" else "ambiguous")
