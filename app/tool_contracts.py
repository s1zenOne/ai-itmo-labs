from datetime import date, datetime
from typing import Annotated, Literal

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    TypeAdapter,
    field_validator,
)

City = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]
Task = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]
DateString = Annotated[str, StringConstraints(pattern=r"^\d{4}-\d{2}-\d{2}$")]
Timestamp = Annotated[
    str,
    StringConstraints(
        pattern=r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(:\d{2}(\.\d+)?)?(Z|[+-]\d{2}:\d{2})$"
    ),
]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class WeatherArgs(Contract):
    city: City


class ScheduleArgs(Contract):
    date: DateString

    @field_validator("date")
    @classmethod
    def calendar_day(cls, value: str):
        date.fromisoformat(value)
        return value


class ReminderArgs(Contract):
    text: Task
    remind_at: Timestamp

    @field_validator("remind_at")
    @classmethod
    def calendar_time(cls, value: str):
        datetime.fromisoformat(value)
        return value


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
    start: Annotated[str, StringConstraints(pattern=r"^([01]\d|2[0-3]):[0-5]\d$")]
    end: Annotated[str, StringConstraints(pattern=r"^([01]\d|2[0-3]):[0-5]\d$")]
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
DESCRIPTIONS = {
    "get_weather": "Текущая погода. Аргумент city включает регион или страну, если они названы.",
    "get_schedule": "Занятия на конкретный календарный день. Аргумент date — YYYY-MM-DD.",
    "add_reminder": "Подготовить напоминание. Сохранить исходную задачу и явное локальное время.",
}
