from datetime import date, datetime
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
    date.fromisoformat(value)
    return value


def iso_timestamp(value: str) -> str:
    datetime.fromisoformat(value)
    return value


DATE = r"[0-9]{4}-[0-9]{2}-[0-9]{2}"
CLOCK = r"(?:[01][0-9]|2[0-3]):[0-5][0-9]"
DateString = Annotated[
    str,
    StringConstraints(pattern=rf"^{DATE}$"),
    AfterValidator(iso_day),
    Field(json_schema_extra={"format": "date"}),
]
ClockString = Annotated[str, StringConstraints(pattern=rf"^{CLOCK}$")]
Timestamp = Annotated[
    str,
    StringConstraints(pattern=rf"^{DATE}T{CLOCK}(?::[0-5][0-9](?:\.[0-9]+)?)?(?:Z|[+-]{CLOCK})$"),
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
