"""Structured-output schema transformations."""

from pydantic import BaseModel, Field, TypeAdapter

from celeste import Modality, create_client
from celeste.auth import NoAuth
from celeste.modalities.text.io import TextInput
from celeste.structured_outputs import StrictJsonSchemaGenerator


class Leaf(BaseModel):
    value: int
    label: str = "default"


class Container(BaseModel):
    leaf: Leaf
    items: list[Leaf]


def _schema(generator: type) -> dict:
    return TypeAdapter(Container).json_schema(schema_generator=generator)


def test_strict_schema_closes_every_object_and_requires_defaults() -> None:
    schema = _schema(StrictJsonSchemaGenerator)

    assert schema["additionalProperties"] is False
    leaf = schema["$defs"]["Leaf"]
    assert leaf["additionalProperties"] is False
    assert set(leaf["required"]) == {"value", "label"}


def test_strict_schema_preserves_explicit_additional_properties() -> None:
    schema = {"type": "object", "additionalProperties": True}
    StrictJsonSchemaGenerator(ref_template="{model}")._add_strict_props(schema)
    assert schema["additionalProperties"] is True


def test_strict_schema_closes_declared_fields_and_inline_items() -> None:
    class Catalog(BaseModel, extra="allow"):
        rows: list[dict[str, str]] = Field(
            json_schema_extra={
                "items": {"type": "object", "properties": {"city": {"type": "string"}}}
            }
        )

    schema = Catalog.model_json_schema(schema_generator=StrictJsonSchemaGenerator)
    assert schema["additionalProperties"] is False
    item = schema["properties"]["rows"]["items"]
    assert item["additionalProperties"] is False
    assert item["required"] == ["city"]


def test_huggingface_list_wrapper_is_strict() -> None:
    client = create_client(
        Modality.TEXT, model="Qwen/Qwen3-4B-Instruct-2507", auth=NoAuth()
    )
    body = client._build_request(TextInput(prompt="List"), output_schema=list[Leaf])
    wrapper = body["response_format"]["json_schema"]["schema"]
    assert wrapper["additionalProperties"] is False
