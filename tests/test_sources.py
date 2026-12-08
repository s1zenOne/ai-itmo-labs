from datetime import UTC, datetime
from unittest.mock import AsyncMock

import pytest

from app import data_sources as src
from app.tool_contracts import AmbiguousPlace
from app.tool_dialog import render


def place(name, region, lat, lon, country="Россия"):
    return {"name": name, "admin1": region, "country": country, "latitude": lat, "longitude": lon}


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("Санкт-Петербург", "Санкт-Петербург, Россия"),
        (
            "Ростов",
            ["Ростов, Ярославская область, Россия", "Ростов-на-Дону, Ростовская область, Россия"],
        ),
        ("Ростов-на-Дону", "Ростов-на-Дону, Ростовская область, Россия"),
        ("Киров, Калужская область", "Киров, Калужская область, Россия"),
    ],
)
async def test_geocoding_uses_complete_and_disambiguated_data(monkeypatch, query, expected):
    mock = AsyncMock(
        return_value={
            "results": [
                {"name": "Санкт-Петербург", "country": "Россия"},
                place("Санкт-Петербург", "Санкт-Петербург", 59.9386, 30.3141),
                place("Ростов", "Ярославская область", 57.1914, 39.4139),
                place("Ростов-на-Дону", "Ростовская область", 47.2314, 39.7233),
                place("Киров", "Кировская область", 58.5966, 49.6601),
                place("Киров", "Калужская область", 54.079, 34.307),
            ]
        }
    )
    monkeypatch.setattr(src, "json_get", mock)
    found = await src.geocode(None, query)
    labels = (
        [place.label for place in found.places]
        if isinstance(found, AmbiguousPlace)
        else found.label
    )
    assert labels == expected
    assert mock.call_args.kwargs["name"] == query.split(",")[0]


async def test_weather_facts_and_timeout(monkeypatch):
    geocoding = {"results": [place("Санкт-Петербург", "Санкт-Петербург", 59.9386, 30.3141)]}
    forecast = {
        "timezone": "Europe/Moscow",
        "current": {
            "time": "2026-12-09T08:30",
            "temperature_2m": -2.0,
            "weather_code": 73,
            "wind_speed_10m": 10.1,
        },
        "current_units": {"temperature_2m": "°C", "wind_speed_10m": "km/h"},
    }
    mock = AsyncMock(
        side_effect=[
            geocoding,
            forecast,
            geocoding,
            src.SourceError("timeout"),
            {"results": []},
            geocoding,
            {"current": {}},
        ]
    )
    monkeypatch.setattr(src, "json_get", mock)
    result = await src.current_weather(None, "Санкт-Петербург")
    assert render(result) == (
        "Санкт-Петербург, Россия\nТемпература: -2 °C\nПогодный код: 73\n"
        "Ветер: 10.1 км/ч\nНаблюдение: 2026-12-09T08:30 (Europe/Moscow), Open-Meteo."
    )
    assert mock.call_args.kwargs["latitude"] == 59.9386
    assert (await src.current_weather(None, "Санкт-Петербург")).code == "timeout"
    assert (await src.current_weather(None, "Неизвестный город")).code == "not_found"
    assert (await src.current_weather(None, "Санкт-Петербург")).code == "bad_response"


async def test_schedule_and_week_boundary():
    data = await src.load_schedule(src.SAMPLE_SCHEDULE)
    known = src.schedule_for(data, "2026-10-12", "Europe/Moscow")
    assert known.lessons[0].model_dump() == {
        "start": "10:00",
        "end": "11:30",
        "title": "Введение в Python",
        "location": "Аудитория А",
    }
    assert not src.schedule_for(data, "2026-10-14", "Europe/Moscow").lessons
    week = src.current_week(data, datetime(2026, 12, 31, 23, tzinfo=UTC), "Europe/Moscow")
    assert [day.date for day in week.days] == [
        "2026-12-28",
        "2026-12-29",
        "2026-12-30",
        "2026-12-31",
        "2027-01-01",
        "2027-01-02",
        "2027-01-03",
    ]
