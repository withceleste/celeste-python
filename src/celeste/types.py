"""Type definitions for Celeste."""

from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, SerializeAsAny

from celeste.artifacts import (
    AudioArtifact,
    DocumentArtifact,
    ImageArtifact,
    VideoArtifact,
)
from celeste.core import InputType

type JsonValue = (
    str | int | float | bool | dict[str, JsonValue] | list[JsonValue] | None
)


def validate_decision_image(value: object) -> object:
    """Only try the image branch for complete serialized artifacts."""
    if isinstance(value, dict) and value.keys() != ImageArtifact.model_fields.keys():
        msg = "Expected a serialized image artifact"
        raise ValueError(msg)
    return value


type DecisionValue = (
    str
    | int
    | float
    | bool
    | Annotated[ImageArtifact, BeforeValidator(validate_decision_image)]
    | dict[str, DecisionValue]
    | list[DecisionValue]
    | None
)

type TextContent = (
    str | JsonValue | SerializeAsAny[BaseModel] | list[SerializeAsAny[BaseModel]]
)
type ToolResultContent = TextContent
type AudioContent = AudioArtifact | list[AudioArtifact]
type DocumentContent = DocumentArtifact | list[DocumentArtifact]
type ImageContent = ImageArtifact | list[ImageArtifact]
type VideoContent = VideoArtifact | list[VideoArtifact]
type EmbeddingsContent = list[float] | list[list[float]]
# Bare list: pydantic cannot build a schema from type[list[X]], while list[Model] still matches.
type OutputSchema = type[BaseModel] | type[list]


class SegmentationMask(BaseModel):
    """A single segmentation mask (RLE) with optional score and box."""

    rle: str
    index: int | None = None
    score: float | None = None
    box: list[float] | None = Field(
        default=None,
        description="Normalized bounding box [cx, cy, w, h] when present.",
    )


type SegmentationContent = list[SegmentationMask]


class BooleanAnswer(BaseModel):
    """Probability that the answer to a yes/no question is yes."""

    type: Literal["boolean"] = "boolean"
    probability: float


class ChoiceAnswer(BaseModel):
    """Most likely option with the probability of every option."""

    type: Literal["choice"] = "choice"
    choice: str
    probabilities: dict[str, float]
    confidence: float


class ScoreAnswer(BaseModel):
    """Expected level with the probability of every level index."""

    type: Literal["score"] = "score"
    score: float
    probabilities: dict[int, float]
    confidence: float


class BoxCoordinates(BaseModel):
    """Box edges as fractions of image height and width, measured from the top-left."""

    top: float
    bottom: float
    left: float
    right: float


class BoxAnswer(BaseModel):
    """Bounding box around the target located in an image."""

    type: Literal["box"] = "box"
    box: BoxCoordinates
    confidence: float | None = None


type DecisionContent = dict[
    str,
    Annotated[
        BooleanAnswer | ChoiceAnswer | ScoreAnswer | BoxAnswer,
        Field(discriminator="type"),
    ],
]

type RawUsage = dict[str, int | float | None]


class TextPart(BaseModel):
    """Text block inside a chat message."""

    type: Literal[InputType.TEXT] = InputType.TEXT
    text: str


class ImagePart(BaseModel):
    """Image block inside a chat message."""

    type: Literal[InputType.IMAGE] = InputType.IMAGE
    image: ImageArtifact


class AudioPart(BaseModel):
    """Audio block inside a chat message."""

    type: Literal[InputType.AUDIO] = InputType.AUDIO
    audio: AudioArtifact


class VideoPart(BaseModel):
    """Video block inside a chat message."""

    type: Literal[InputType.VIDEO] = InputType.VIDEO
    video: VideoArtifact


class DocumentPart(BaseModel):
    """Document block inside a chat message."""

    type: Literal[InputType.DOCUMENT] = InputType.DOCUMENT
    document: DocumentArtifact


type MessagePart = Annotated[
    TextPart | ImagePart | AudioPart | VideoPart | DocumentPart,
    Field(discriminator="type"),
]
type MessageContent = str | list[MessagePart]


class Role(StrEnum):
    """Message role in a conversation."""

    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"
    DEVELOPER = "developer"


class ToolCall(BaseModel):
    """A tool call returned by the model."""

    model_config = ConfigDict(extra="allow")

    id: str
    name: str
    arguments: dict[str, Any]


class ToolActivityStatus(StrEnum):
    """Lifecycle of a native (server-side) tool invocation during streaming."""

    STARTED = "started"
    COMPLETED = "completed"


class ToolActivity(BaseModel):
    """A native tool invocation surfaced live in a streaming chunk."""

    tool_name: str
    status: ToolActivityStatus


class Message(BaseModel):
    """A message in a conversation."""

    model_config = ConfigDict(extra="allow")

    role: Role
    content: MessageContent
    tool_calls: list[ToolCall] | None = None
    reasoning: str | None = None
    signature: list[dict[str, Any]] | None = None
    container: dict[str, Any] | None = None


__all__ = [
    "AudioContent",
    "AudioPart",
    "BooleanAnswer",
    "BoxAnswer",
    "BoxCoordinates",
    "ChoiceAnswer",
    "DecisionContent",
    "DecisionValue",
    "DocumentContent",
    "DocumentPart",
    "EmbeddingsContent",
    "ImageContent",
    "ImagePart",
    "JsonValue",
    "Message",
    "MessageContent",
    "MessagePart",
    "OutputSchema",
    "RawUsage",
    "Role",
    "ScoreAnswer",
    "SegmentationContent",
    "SegmentationMask",
    "TextContent",
    "TextPart",
    "ToolActivity",
    "ToolActivityStatus",
    "ToolCall",
    "ToolResultContent",
    "VideoContent",
    "VideoPart",
]
