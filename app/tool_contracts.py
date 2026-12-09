from datetime import date, datetime, time
from typing import Annotated, Literal

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    TypeAdapter,
)

City = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]
Task = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]


def iso_day(value: str) -> str:
    if date.fromisoformat(value).isoformat() != value:
        raise ValueError("use YYYY-MM-DD")
    return value


def iso_minute(value: str) -> str:
    if len(value) != 5 or time.fromisoformat(value).isoformat(timespec="minutes") != value:
        raise ValueError("use HH:MM")
    return value


def iso_timestamp(value: str) -> str:
    day, separator, clock_with_zone = value.partition("T")
    if not separator:
        raise ValueError("use an ISO timestamp with an explicit UTC offset")
    iso_day(day)
    if clock_with_zone.endswith("Z"):
        clock = clock_with_zone[:-1]
    elif clock_with_zone[-6:-5] in {"+", "-"}:
        iso_minute(clock_with_zone[-5:])
        clock = clock_with_zone[:-6]
    else:
        raise ValueError("use an explicit UTC offset")
    iso_minute(clock[:5])
    if len(clock) > 5:
        seconds, dot, fraction = clock[6:].partition(".")
        if (
            clock[5] != ":"
            or len(seconds) != 2
            or not seconds.isascii()
            or not seconds.isdigit()
            or (dot and not (fraction.isascii() and fraction.isdigit()))
        ):
            raise ValueError("use seconds and optional fractional seconds")
    datetime.fromisoformat(value)
    return value


DateString = Annotated[str, AfterValidator(iso_day), Field(json_schema_extra={"format": "date"})]
ClockString = Annotated[str, AfterValidator(iso_minute), Field(description="HH:MM")]
Timestamp = Annotated[
    str,
    AfterValidator(iso_timestamp),
    Field(description="YYYY-MM-DDTHH:MM[:SS[.fraction]] with an explicit UTC offset or Z"),
]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class WeatherArgs(Contract):
    city: City


class ScheduleArgs(Contract):
    date: DateString


class ReminderArgs(Contract):
    text: Task
    remind_at: Timestamp


class ErrorResult(Contract):
    status: Literal["error"] = "error"
    code: Literal[
        "invalid_arguments",
        "not_found",
        "unavailable",
        "timeout",
        "bad_response",
        "forbidden",
        "expired",
        "cancelled",
        "past",
    ]


class Place(Contract):
    name: str
    country: str
    region: str
    latitude: Annotated[float, Field(ge=-90, le=90)]
    longitude: Annotated[float, Field(ge=-180, le=180)]

    @property
    def label(self) -> str:
        return ", ".join(
            dict.fromkeys(part for part in (self.name, self.region, self.country) if part)
        )


class WeatherAtArgs(Contract):
    place: Place


class AmbiguousPlace(Contract):
    status: Literal["ambiguous"] = "ambiguous"
    places: list[Place]


class WeatherResult(Contract):
    status: Literal["ok"] = "ok"
    place: Place
    temperature_c: float
    weather_code: int
    wind_kmh: float
    observed_at: str
    timezone: str


class Lesson(Contract):
    start: ClockString
    end: ClockString
    title: str
    location: str


class ScheduleResult(Contract):
    status: Literal["ok"] = "ok"
    date: DateString
    timezone: str
    lessons: list[Lesson]


class WeekResult(Contract):
    timezone: str
    days: list[ScheduleResult]


class ReminderResult(Contract):
    status: Literal["ok"] = "ok"
    id: str
    remind_at: AwareDatetime
    timezone: str
    created: bool


WEEK = "schedule://current-week"
INPUTS = {"get_weather": WeatherArgs, "get_schedule": ScheduleArgs, "add_reminder": ReminderArgs}
OUTPUTS = {
    "get_weather": TypeAdapter(WeatherResult | AmbiguousPlace | ErrorResult),
    "get_schedule": TypeAdapter(ScheduleResult | ErrorResult),
    "add_reminder": TypeAdapter(ReminderResult | ErrorResult),
}
WEATHER_AT_OUTPUT = TypeAdapter(WeatherResult | ErrorResult)
DESCRIPTIONS = {
    "get_weather": "Текущая погода. Аргумент city включает регион или страну, если они названы.",
    "get_schedule": "Занятия на конкретный календарный день. Аргумент date — YYYY-MM-DD.",
    "add_reminder": "Подготовить напоминание. Сохранить исходную задачу и явное локальное время.",
}
