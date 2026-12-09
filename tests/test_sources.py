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


async def test_weather_at_confirmed_place_uses_only_forecast_endpoint(monkeypatch):
    geocoding = {
        "results": [
            place("Москва", "Москва", 55.75204, 37.61781),
            place("Москва", "Тверская Область", 56.91775, 32.16579),
        ]
    }
    mock = AsyncMock(return_value=geocoding)
    monkeypatch.setattr(src, "json_get", mock)
    by_name = await src.current_weather(None, "Москва, Россия")
    assert isinstance(by_name, AmbiguousPlace)
    assert [candidate.label for candidate in by_name.places] == [
        "Москва, Россия",
        "Москва, Тверская Область, Россия",
    ]

    capital = by_name.places[0]
    mock.reset_mock()
    mock.return_value = {
        "timezone": "Europe/Moscow",
        "current": {
            "time": "2026-12-09T19:30",
            "temperature_2m": -2,
            "weather_code": 73,
            "wind_speed_10m": 10.1,
        },
        "current_units": {"temperature_2m": "°C", "wind_speed_10m": "km/h"},
    }
    by_coordinates = await src.weather_at_place(None, capital)
    mock.assert_awaited_once_with(
        None,
        src.FORECAST,
        latitude=55.75204,
        longitude=37.61781,
        current="temperature_2m,weather_code,wind_speed_10m",
        timezone="auto",
        wind_speed_unit="kmh",
    )
    assert by_coordinates.place == capital
    assert by_coordinates.temperature_c == -2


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
