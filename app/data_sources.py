import asyncio
import json
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from aiohttp import ClientError, ClientSession, ClientTimeout
from pydantic import TypeAdapter, ValidationError

from app.tool_contracts import (
    AmbiguousPlace,
    ErrorResult,
    Lesson,
    Place,
    ScheduleResult,
    WeatherResult,
    WeekResult,
)

GEOCODING = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST = "https://api.open-meteo.com/v1/forecast"
SAMPLE_SCHEDULE = Path(__file__).with_name("fixtures") / "schedule.json"


class SourceError(Exception):
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


async def json_get(session: ClientSession, endpoint: str, **params):
    try:
        async with session.get(endpoint, params=params, timeout=ClientTimeout(total=6)) as response:
            if response.status != 200:
                raise SourceError("unavailable")
            data = await response.json()
            if not isinstance(data, dict):
                raise SourceError("bad_response")
            return data
    except TimeoutError:
        raise SourceError("timeout") from None
    except ClientError:
        raise SourceError("unavailable") from None
    except ValueError:
        raise SourceError("bad_response") from None


def normalize(text: str) -> str:
    return " ".join(text.casefold().replace("ё", "е").split())


async def geocode(session: ClientSession, query: str) -> Place | AmbiguousPlace:
    name, *qualifiers = (part.strip() for part in query.split(","))
    result = await json_get(session, GEOCODING, name=name, count=30, language="ru", format="json")
    rows = result.get("results", [])
    if not isinstance(rows, list):
        raise SourceError("bad_response")
    matches, alternatives = [], []
    for row in rows:
        try:
            place = Place(
                name=row["name"],
                country=row["country"],
                region=row.get("admin1") or "",
                latitude=row["latitude"],
                longitude=row["longitude"],
            )
            if not place.name.strip() or not place.country.strip():
                continue
        except (KeyError, TypeError, ValidationError):
            continue
        if not all(normalize(value) in normalize(place.label) for value in qualifiers):
            continue
        proposed = normalize(place.name)
        if proposed == normalize(name):
            matches.append(place)
        elif proposed.startswith(f"{normalize(name)}-") or proposed.startswith(
            f"{normalize(name)} "
        ):
            alternatives.append(place)
    if not qualifiers and alternatives and matches:
        matches += alternatives
    unique = {place.label: place for place in (matches or alternatives)}
    if not unique:
        raise SourceError("not_found")
    if len(unique) > 1:
        return AmbiguousPlace(places=list(unique.values())[:8])
    return next(iter(unique.values()))


async def current_weather(
    session: ClientSession, city: str
) -> WeatherResult | AmbiguousPlace | ErrorResult:
    try:
        place = await geocode(session, city)
    except SourceError as exc:
        return ErrorResult(code=exc.code)
    if isinstance(place, AmbiguousPlace):
        return place
    return await weather_at_place(session, place)


async def weather_at_place(session: ClientSession, place: Place) -> WeatherResult | ErrorResult:
    try:
        result = await json_get(
            session,
            FORECAST,
            latitude=place.latitude,
            longitude=place.longitude,
            current="temperature_2m,weather_code,wind_speed_10m",
            timezone="auto",
            wind_speed_unit="kmh",
        )
        current, units = result["current"], result["current_units"]
        if units["temperature_2m"] != "°C" or units["wind_speed_10m"] != "km/h":
            raise SourceError("bad_response")
        datetime.fromisoformat(current["time"])
        ZoneInfo(result["timezone"])
        return WeatherResult(
            place=place,
            temperature_c=current["temperature_2m"],
            weather_code=current["weather_code"],
            wind_kmh=current["wind_speed_10m"],
            observed_at=current["time"],
            timezone=result["timezone"],
        )
    except SourceError as exc:
        return ErrorResult(code=exc.code)
    except (KeyError, TypeError, ValueError):
        return ErrorResult(code="bad_response")


async def load_schedule(path: Path) -> dict[str, list[Lesson]]:
    try:
        text = await asyncio.to_thread(path.read_text, encoding="utf-8")
        raw = TypeAdapter(dict[str, list[Lesson]]).validate_python(json.loads(text))
        if any(lesson.end <= lesson.start for lessons in raw.values() for lesson in lessons):
            raise ValueError
        return raw
    except (OSError, ValueError):
        raise SourceError("bad_response") from None


def schedule_for(data: dict[str, list[Lesson]], iso: str, timezone: str) -> ScheduleResult:
    return ScheduleResult(date=iso, timezone=timezone, lessons=data.get(iso, []))


def current_week(data: dict[str, list[Lesson]], now: datetime, timezone: str) -> WeekResult:
    today = now.astimezone(ZoneInfo(timezone)).date()
    monday = today - timedelta(days=today.weekday())
    return WeekResult(
        timezone=timezone,
        days=[
            schedule_for(data, (monday + timedelta(days=offset)).isoformat(), timezone)
            for offset in range(7)
        ],
    )
