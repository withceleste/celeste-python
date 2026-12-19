"""Input and output types for generation operations."""

import inspect
import types
from typing import Any, get_args, get_origin

from pydantic import BaseModel, ConfigDict, Field

from celeste.artifacts import (
    AudioArtifact,
    DocumentArtifact,
    ImageArtifact,
    VideoArtifact,
)
from celeste.constraints import Constraint
from celeste.core import InputType
from celeste.grounding import Grounding
from celeste.tools import ToolCall


class Input(BaseModel):
    """Base class for modality-specific input types."""

    pass


class FinishReason(BaseModel):
    """Base class for modality-specific finish reasons used in chunks and outputs."""

    reason: str | None = None
    message: str | None = None


class Usage(BaseModel):
    """Base class for modality-specific usage metrics."""

    pass


class Output[Content](BaseModel):
    """Base output class with generic content type."""

    model_config = ConfigDict(ser_json_bytes="base64", val_json_bytes="base64")

    content: Content
    usage: Usage = Field(default_factory=Usage)
    finish_reason: FinishReason | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    tool_calls: list[ToolCall] = Field(default_factory=list)
    grounding: Grounding | None = None


class Chunk[Content](BaseModel):
    """Incremental chunk from streaming response with generic content type."""

    model_config = ConfigDict(ser_json_bytes="base64", val_json_bytes="base64")

    content: Content
    finish_reason: FinishReason | None = None
    usage: Usage | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


# Centralized mapping: field type → InputType
INPUT_TYPE_MAPPING: dict[type, InputType] = {
    str: InputType.TEXT,
    ImageArtifact: InputType.IMAGE,
    VideoArtifact: InputType.VIDEO,
    AudioArtifact: InputType.AUDIO,
    DocumentArtifact: InputType.DOCUMENT,
}


def _extract_input_type(param_type: type) -> InputType | None:
    """Extract InputType from a type, handling unions and generics.

    Args:
        param_type: The type annotation to inspect.

    Returns:
        InputType if found in the type or its nested types, None otherwise.
    """
    # Direct match
    if param_type in INPUT_TYPE_MAPPING:
        return INPUT_TYPE_MAPPING[param_type]

    # Handle union types (X | Y) and generics (list[X])
    origin = get_origin(param_type)
    if origin is types.UnionType or origin is not None:
        for arg in get_args(param_type):
            result = _extract_input_type(arg)
            if result is not None:
                return result

    return None


def get_constraint_input_type(constraint: Constraint) -> InputType | None:
    """Get InputType from constraint's _artifact_type ClassVar or __call__ signature.

    Args:
        constraint: The constraint to inspect.

    Returns:
        InputType if the constraint accepts a mapped artifact type, None otherwise.
    """
    # Fast path: check _artifact_type ClassVar (media constraints)
    artifact_type = getattr(constraint, "_artifact_type", None)
    if artifact_type is not None and artifact_type in INPUT_TYPE_MAPPING:
        return INPUT_TYPE_MAPPING[artifact_type]

    # Otherwise introspect the __call__ signature (Str, other constraints)
    annotations = inspect.get_annotations(constraint.__call__, eval_str=True)
    for param_type in annotations.values():
        result = _extract_input_type(param_type)
        if result is not None:
            return result
    return None


__all__ = [
    "INPUT_TYPE_MAPPING",
    "Chunk",
    "FinishReason",
    "Input",
    "Output",
    "Usage",
    "get_constraint_input_type",
]
