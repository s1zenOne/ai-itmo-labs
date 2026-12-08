import asyncio
import json
import re
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, StringConstraints, TypeAdapter

from app.tool_contracts import Contract, ErrorResult

CATALOG = "materials://catalog"
CORPUS = Path(__file__).with_name("fixtures") / "materials.json"
LINK = "https://github.com/s1zenOne/ai-itmo-labs/blob/codex/lab3/docs/materials.md"


class MaterialEntry(Contract):
    id: Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9-]{1,39}$")]
    title: Annotated[str, StringConstraints(min_length=1, max_length=120)]
    keywords: Annotated[list[str], Field(min_length=1, max_length=15)]

    @property
    def url(self) -> str:
        return f"{LINK}#{self.id}"


class Material(MaterialEntry):
    fact: Annotated[str, StringConstraints(min_length=1, max_length=800)]


class Catalog(Contract):
    entries: Annotated[list[MaterialEntry], Field(max_length=50)]


class SearchArgs(Contract):
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=250)]


class MaterialsResult(Contract):
    status: Literal["ok"] = "ok"
    matches: Annotated[list[Material], Field(max_length=3)]


async def load_materials() -> list[Material]:
    raw = await asyncio.to_thread(CORPUS.read_text, encoding="utf-8")
    return TypeAdapter(list[Material]).validate_python(json.loads(raw))


def material_catalog(materials: list[Material]) -> Catalog:
    return Catalog(
        entries=[
            MaterialEntry(id=entry.id, title=entry.title, keywords=entry.keywords)
            for entry in materials
        ]
    )


def search_materials(materials: list[Material], args: SearchArgs) -> MaterialsResult:
    words = set(re.findall(r"[\w-]{3,}", args.query.casefold()))
    scored = [
        (sum(any(word.startswith(tag) for word in words) for tag in entry.keywords), entry)
        for entry in materials
    ]
    sorted_matches = sorted(scored, key=lambda match: (-match[0], match[1].id))
    return MaterialsResult(matches=[entry for score, entry in sorted_matches[:3] if score > 0])


MATERIAL_OUTPUT = TypeAdapter(MaterialsResult | ErrorResult)
