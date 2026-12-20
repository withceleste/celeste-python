"""Tool-call arguments are validated at the response boundary."""

from collections.abc import AsyncIterator
from datetime import date
from enum import StrEnum
from typing import Any

import pytest
from pydantic import (
    AliasChoices,
    AliasPath,
    BaseModel,
    Field,
    RootModel,
    computed_field,
)

from celeste.exceptions import ValidationError
from celeste.io import Chunk, Output
from celeste.modalities.text.io import TextOutput
from celeste.parameters import Parameters
from celeste.streaming import Stream
from celeste.tools import (
    CodeExecution,
    ToolCall,
    _parse_tool_arguments,
    validate_tool_calls,
)


class ImageId(StrEnum):
    IMG_1 = "img-1"


class AnalyzeImageParams(BaseModel):
    image_id: ImageId


class NullableParams(BaseModel):
    first_frame: None = None


def _tool(parameters: type[BaseModel]) -> dict[str, object]:
    return {"name": "analyze_image", "parameters": parameters}


def test_validation_preserves_normalized_arguments_and_provider_fields() -> None:
    call = ToolCall(
        id="call-1",
        name="analyze_image",
        arguments={"image_id": "img-1"},
        thoughtSignature="sig-1",
    )

    assert validate_tool_calls([call], [_tool(AnalyzeImageParams)]) == [call]
    assert call.thoughtSignature == "sig-1"


@pytest.mark.parametrize(
    ("arguments", "parameters", "match"),
    [
        ({"image_id": "fake"}, AnalyzeImageParams, "fake"),
        ({"first_frame": "img-1"}, NullableParams, "first_frame"),
    ],
)
def test_invalid_arguments_fail(
    arguments: dict[str, object], parameters: type[BaseModel], match: str
) -> None:
    call = ToolCall(id="call-1", name="analyze_image", arguments=arguments)
    with pytest.raises(ValidationError, match=match):
        validate_tool_calls([call], [_tool(parameters)])


@pytest.mark.parametrize("arguments", [{}, {"first_frame": None}])
def test_nullable_argument_accepts_omission_or_null(
    arguments: dict[str, object],
) -> None:
    call = ToolCall(id="call-1", name="analyze_image", arguments=arguments)
    assert validate_tool_calls([call], [_tool(NullableParams)]) == [call]


def test_raw_schema_and_builtin_tools_are_not_locally_validated() -> None:
    call = ToolCall(id="call-1", name="raw_tool", arguments={"anything": "ok"})
    tools = [
        {"name": "raw_tool", "parameters": {"type": "object"}},
        CodeExecution(),
    ]
    assert validate_tool_calls([call], tools) == [call]


class _Stream(Stream[Output[str], Parameters, Chunk[str]]):
    _chunk_class = Chunk[str]
    _output_class = Output[str]
    _empty_content = ""
    returned_tool_calls: list[ToolCall]

    def _aggregate_content(self, chunks: list[Chunk[str]]) -> str:
        return "".join(chunk.content for chunk in chunks)

    def _aggregate_tool_calls(
        self, chunks: list[Chunk[str]], raw_events: list[dict[str, Any]]
    ) -> list[ToolCall]:
        return self.returned_tool_calls


async def _empty_events() -> AsyncIterator[dict[str, Any]]:
    if False:
        yield {}


def test_stream_validates_aggregated_tool_calls() -> None:
    stream = _Stream(_empty_events(), tools=[_tool(AnalyzeImageParams)])
    stream.returned_tool_calls = [
        ToolCall(id="call-1", name="analyze_image", arguments={"image_id": "fake"})
    ]

    with pytest.raises(ValidationError, match="fake"):
        stream._parse_output(
            [Chunk[str](content="ok")], tools=[_tool(AnalyzeImageParams)]
        )


def test_strict_tool_arguments_round_trip_with_input_aliases() -> None:
    class Schedule(BaseModel, strict=True):
        start_date: date = Field(alias="startDate")

        @computed_field  # type: ignore[prop-decorator]
        @property
        def year(self) -> int:
            return self.start_date.year

    call = ToolCall(id="a", name="analyze_image", arguments={"startDate": "2026-01-01"})
    assert validate_tool_calls([call], [_tool(Schedule)]) == [call]
    output = TextOutput(
        content=Schedule.model_validate_json('{"startDate":"2026-01-01"}')
    )
    assert output.message.content == '{"startDate":"2026-01-01"}'


def test_replay_uses_validation_names_for_nested_arguments() -> None:
    class City(BaseModel):
        name: str = Field(
            validation_alias=AliasChoices(AliasPath("location", "name"), "cityName"),
            serialization_alias="displayName",
        )

    class Route(BaseModel):
        stops: list[City] = Field(validation_alias=AliasChoices("stops", "via"))
        count: int

    call = ToolCall(
        id="a",
        name="analyze_image",
        arguments={"stops": [{"cityName": "Paris"}], "count": "1"},
    )
    tools = [_tool(Route)]
    checked = validate_tool_calls([call], tools)
    assert checked[0].arguments == {"stops": [{"cityName": "Paris"}], "count": 1}
    assert validate_tool_calls(checked, tools) == checked
    answer = TextOutput(content=City(cityName="Paris"))
    assert answer.message.content == '{"cityName":"Paris"}'


def test_tool_replay_preserves_aliases_inside_integer_keyed_maps() -> None:
    class City(BaseModel):
        name: str = Field(alias="cityName")

    class Route(BaseModel):
        stops: dict[int, City]

    arguments = {"stops": {"1": {"cityName": "Paris"}}}
    call = ToolCall(id="a", name="analyze_image", arguments=arguments)
    assert validate_tool_calls([call], [_tool(Route)]) == [call]


def test_replay_uses_validation_names_below_a_root_model() -> None:
    class City(BaseModel):
        name: str = Field(alias="cityName")

    cities = RootModel[list[City]]([City(cityName="Paris")])
    assert TextOutput(content=cities).message.content == '[{"cityName":"Paris"}]'


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity"])
def test_tool_arguments_reject_non_json_numbers(literal: str) -> None:
    with pytest.raises(ValidationError, match="not valid JSON"):
        _parse_tool_arguments('{"cost":' + literal + "}", name="cost")
