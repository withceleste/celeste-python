"""Unit tests for provider request building from multimodal messages."""

import pytest
from pydantic import SecretStr

from celeste import (
    AudioPart,
    DocumentPart,
    ImagePart,
    Message,
    MessagePart,
    Model,
    Role,
    TextPart,
    ToolCall,
    VideoPart,
    create_client,
)
from celeste.artifacts import (
    AudioArtifact,
    DocumentArtifact,
    ImageArtifact,
    VideoArtifact,
)
from celeste.auth import AuthHeader, NoAuth
from celeste.core import Modality, Operation, Provider
from celeste.mime_types import (
    AudioMimeType,
    DocumentMimeType,
    ImageMimeType,
    VideoMimeType,
)
from celeste.modalities.text.io import TextInput, TextOutput
from celeste.modalities.text.providers.anthropic.client import AnthropicTextClient
from celeste.modalities.text.providers.cohere.client import CohereTextClient
from celeste.modalities.text.providers.google.interactions import (
    GoogleInteractionsTextClient,
)
from celeste.modalities.text.providers.mistral.client import MistralTextClient
from celeste.modalities.text.providers.moonshot.client import MoonshotTextClient
from celeste.modalities.text.providers.openai.client import OpenAITextClient
from celeste.providers.google.auth import GoogleADC


def _model(provider: Provider) -> Model:
    return Model(
        id="test-model",
        provider=provider,
        display_name="Test Model",
        operations={Modality.TEXT: {Operation.GENERATE}},
    )


def _auth(provider: Provider) -> AuthHeader:
    if provider == Provider.GOOGLE:
        return AuthHeader(secret=SecretStr("test"), header="x-goog-api-key", prefix="")
    if provider == Provider.ANTHROPIC:
        return AuthHeader(secret=SecretStr("test"), header="x-api-key", prefix="")
    return AuthHeader(secret=SecretStr("test"))


def _image() -> ImageArtifact:
    return ImageArtifact(data=b"img", mime_type=ImageMimeType.PNG)


def _document() -> DocumentArtifact:
    return DocumentArtifact(data=b"doc", mime_type=DocumentMimeType.PDF)


def _message(*parts: MessagePart) -> Message:
    return Message(role=Role.USER, content=list(parts))


def test_openai_message_parts_include_image_and_document_blocks() -> None:
    client = OpenAITextClient(
        model=_model(Provider.OPENAI),
        provider=Provider.OPENAI,
        auth=_auth(Provider.OPENAI),
    )

    request = client._init_request(
        TextInput(
            messages=[
                _message(
                    TextPart(text="inspect"),
                    ImagePart(image=_image()),
                    DocumentPart(document=_document()),
                )
            ]
        )
    )

    content = request["input"][0]["content"]
    assert content[0] == {"type": "input_text", "text": "inspect"}
    assert content[1]["type"] == "input_image"
    assert content[1]["image_url"].startswith("data:image/png;base64,")
    assert content[2]["type"] == "input_file"
    assert content[2]["file_data"].startswith("data:application/pdf;base64,")


def test_openai_document_with_blank_path_uses_file_url() -> None:
    client = OpenAITextClient(
        model=_model(Provider.OPENAI),
        provider=Provider.OPENAI,
        auth=_auth(Provider.OPENAI),
    )
    document = DocumentArtifact(url="https://example.com/paper.pdf", path="  ")
    request = client._init_request(TextInput(document=document))
    assert request["input"][0]["content"] == [
        {"type": "input_file", "file_url": document.url}
    ]


def test_chat_completions_message_parts_include_media_blocks() -> None:
    client = MistralTextClient(
        model=_model(Provider.MISTRAL),
        provider=Provider.MISTRAL,
        auth=_auth(Provider.MISTRAL),
    )

    request = client._init_request(
        TextInput(
            messages=[
                _message(
                    ImagePart(image=_image()),
                    VideoPart(
                        video=VideoArtifact(data=b"vid", mime_type=VideoMimeType.MP4)
                    ),
                    DocumentPart(document=_document()),
                    TextPart(text="inspect"),
                )
            ]
        )
    )

    content = request["messages"][0]["content"]
    assert content[0]["type"] == "image_url"
    assert content[0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert content[1]["type"] == "video_url"
    assert content[1]["video_url"]["url"].startswith("data:video/mp4;base64,")
    assert content[2]["type"] == "document_url"
    assert content[2]["document_url"].startswith("data:application/pdf;base64,")
    assert content[3] == {"type": "text", "text": "inspect"}


def test_moonshot_replays_assistant_reasoning() -> None:
    client = MoonshotTextClient(
        model=_model(Provider.MOONSHOT),
        provider=Provider.MOONSHOT,
        auth=_auth(Provider.MOONSHOT),
    )

    request = client._init_request(
        TextInput(
            messages=[
                Message(
                    role=Role.ASSISTANT,
                    content="answer",
                    reasoning="thinking",
                )
            ]
        )
    )

    assert request["messages"][0]["reasoning_content"] == "thinking"


def test_chat_completions_assistant_tool_call_serializes_message_parts() -> None:
    client = MistralTextClient(
        model=_model(Provider.MISTRAL),
        provider=Provider.MISTRAL,
        auth=_auth(Provider.MISTRAL),
    )

    request = client._init_request(
        TextInput(
            messages=[
                Message(
                    role=Role.ASSISTANT,
                    content=[TextPart(text="checking")],
                    tool_calls=[
                        ToolCall(
                            id="call_1",
                            name="lookup",
                            arguments={"query": "weather"},
                        )
                    ],
                )
            ]
        )
    )

    message = request["messages"][0]
    assert message["content"] == [{"type": "text", "text": "checking"}]
    assert message["tool_calls"][0]["function"]["name"] == "lookup"


def test_google_message_parts_include_all_media_blocks() -> None:
    client = GoogleInteractionsTextClient(
        model=_model(Provider.GOOGLE),
        provider=Provider.GOOGLE,
        auth=_auth(Provider.GOOGLE),
    )

    request = client._init_request(
        TextInput(
            messages=[
                _message(
                    ImagePart(image=_image()),
                    VideoPart(
                        video=VideoArtifact(data=b"vid", mime_type=VideoMimeType.MP4)
                    ),
                    AudioPart(
                        audio=AudioArtifact(data=b"aud", mime_type=AudioMimeType.MP3)
                    ),
                    DocumentPart(document=_document()),
                    TextPart(text="inspect"),
                )
            ]
        )
    )

    parts = request["input"][0]["content"]
    assert [(part.get("type"), part.get("mime_type")) for part in parts[:4]] == [
        ("image", "image/png"),
        ("video", "video/mp4"),
        ("audio", "audio/mpeg"),
        ("document", "application/pdf"),
    ]
    assert parts[-1] == {"type": "text", "text": "inspect"}


def test_anthropic_message_parts_include_image_and_document_sources() -> None:
    client = AnthropicTextClient(
        model=_model(Provider.ANTHROPIC),
        provider=Provider.ANTHROPIC,
        auth=_auth(Provider.ANTHROPIC),
    )

    request = client._init_request(
        TextInput(
            messages=[
                _message(
                    ImagePart(image=_image()),
                    DocumentPart(document=_document()),
                    TextPart(text="inspect"),
                )
            ]
        )
    )

    content = request["messages"][0]["content"]
    assert content[0]["type"] == "image"
    assert content[0]["source"]["data"] == "aW1n"
    assert content[1]["type"] == "document"
    assert content[1]["source"]["data"] == "ZG9j"
    assert content[2] == {"type": "text", "text": "inspect"}


def test_cohere_message_parts_include_image_block() -> None:
    client = CohereTextClient(
        model=_model(Provider.COHERE),
        provider=Provider.COHERE,
        auth=_auth(Provider.COHERE),
    )

    request = client._init_request(
        TextInput(messages=[_message(ImagePart(image=_image()), TextPart(text="look"))])
    )

    content = request["messages"][0]["content"]
    assert content[0]["type"] == "image_url"
    assert content[0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert content[1] == {"type": "text", "text": "look"}


def test_openresponses_assistant_tool_call_preserves_message_content() -> None:
    client = OpenAITextClient(
        model=_model(Provider.OPENAI),
        provider=Provider.OPENAI,
        auth=_auth(Provider.OPENAI),
    )

    request = client._init_request(
        TextInput(
            messages=[
                Message(
                    role=Role.ASSISTANT,
                    content=[TextPart(text="checking")],
                    tool_calls=[
                        ToolCall(
                            id="call_1",
                            name="lookup",
                            arguments={"query": "weather"},
                        )
                    ],
                )
            ]
        )
    )

    assert request["input"][0] == {
        "role": "assistant",
        "content": [{"type": "output_text", "text": "checking"}],
    }
    assert request["input"][1]["type"] == "function_call"
    assert request["input"][1]["name"] == "lookup"


def test_claude_and_responses_only_replay_their_own_blocks() -> None:
    claude = create_client(Modality.TEXT, model="claude-haiku-4-5", auth=NoAuth())
    openai = create_client(Modality.TEXT, model="gpt-4o-mini", auth=NoAuth())
    answer = TextOutput(
        content="Paris",
        signature=[
            {"type": "thinking", "thinking": "Plan", "signature": "sig"},
            {"type": "text", "text": "Paris"},
        ],
        container={"id": "session"},
    )
    saved = Message.model_validate_json(answer.message.model_dump_json())
    inputs = TextInput(messages=[saved])
    assert openai._init_request(inputs)["input"] == [
        {"role": "assistant", "content": "Paris"}
    ]
    native = claude._init_request(inputs)
    assert native["messages"][0]["content"] == answer.signature
    assert native["container"] == "session"

    reply = TextOutput(content="Berlin", signature=[{"type": "reasoning", "id": "rs"}])
    inputs = TextInput(messages=[reply.message])
    assert claude._init_request(inputs)["messages"][0]["content"] == [
        {"type": "text", "text": "Berlin"}
    ]
    assert openai._init_request(inputs)["input"] == [
        {"type": "reasoning", "id": "rs"},
        {"role": "assistant", "content": "Berlin"},
    ]


def test_google_replay_distinguishes_vertex_parts_from_interactions_steps() -> None:
    model = "gemini-3.5-flash-lite"
    vertex = create_client(
        Modality.TEXT, model=model, auth=GoogleADC(project_id="test")
    )
    interactions = create_client(Modality.TEXT, model=model, auth=NoAuth())
    answer = TextOutput(
        content="Paris", signature=[{"text": "Paris", "thoughtSignature": "signed"}]
    )
    request = interactions._init_request(TextInput(messages=[answer.message]))
    assert request["input"] == [
        {"type": "model_output", "content": [{"type": "text", "text": "Paris"}]}
    ]
    reply = TextOutput(
        content="Berlin", signature=[{"type": "thought", "signature": "sig"}]
    )
    request = vertex._init_request(TextInput(messages=[reply.message]))
    assert request["contents"] == [{"role": "model", "parts": [{"text": "Berlin"}]}]


def test_file_search_call_replays_only_in_its_native_format() -> None:
    interactions = create_client(
        Modality.TEXT, model="gemini-3.5-flash-lite", auth=NoAuth()
    )
    openai = create_client(Modality.TEXT, model="gpt-4o-mini", auth=NoAuth())
    search = {"type": "file_search_call", "id": "search"}
    steps = [search, {"type": "file_search_result", "call_id": "search"}]
    inputs = TextInput(messages=[TextOutput(content="Paris", signature=steps).message])
    assert interactions._init_request(inputs)["input"][:2] == steps
    assert openai._init_request(inputs)["input"] == [
        {"role": "assistant", "content": "Paris"}
    ]

    output = [
        {**search, "status": "completed", "queries": ["capital"]},
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "Paris"}],
        },
    ]
    inputs = TextInput(messages=[TextOutput(content="Paris", signature=output).message])
    assert openai._init_request(inputs)["input"] == output
    assert interactions._init_request(inputs)["input"] == [
        {"type": "model_output", "content": [{"type": "text", "text": "Paris"}]}
    ]


@pytest.mark.parametrize(
    "provider", [Provider.DEEPSEEK, Provider.MOONSHOT, Provider.MISTRAL]
)
def test_chat_completions_omits_signed_thinking(provider: Provider) -> None:
    client = create_client(Modality.TEXT, model=_model(provider), auth=NoAuth())
    answer = TextOutput(
        content="Paris",
        reasoning="Plan",
        signature=[{"type": "thinking", "thinking": "Plan", "signature": "sig"}],
        container={"id": "session"},
    )
    request = client._init_request(TextInput(messages=[answer.message]))
    assert request["messages"] == [{"role": "assistant", "content": "Paris"}]
