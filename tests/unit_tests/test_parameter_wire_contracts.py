from datetime import date
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError, create_model

from celeste import Provider, get_model
from celeste.artifacts import ImageArtifact
from celeste.exceptions import ConstraintViolationError
from celeste.mime_types import AudioMimeType, ImageMimeType
from celeste.modalities.audio.parameters import AudioParameter
from celeste.modalities.audio.providers.elevenlabs import parameters as elevenlabs_audio
from celeste.modalities.audio.providers.google import parameters as google_audio
from celeste.modalities.audio.providers.groq import parameters as groq_audio
from celeste.modalities.audio.providers.mistral import parameters as mistral_audio
from celeste.modalities.audio.providers.openai import parameters as openai_audio
from celeste.modalities.images.parameters import ImageParameter
from celeste.modalities.images.providers.bfl import parameters as bfl
from celeste.modalities.images.providers.byteplus import parameters as byteplus_images
from celeste.modalities.images.providers.google import parameters as google_images
from celeste.modalities.images.providers.openai import parameters as openai_images
from celeste.modalities.images.providers.topazlabs import parameters as topazlabs
from celeste.modalities.live.parameters import LiveParameter
from celeste.modalities.live.providers.google import parameters as google_live
from celeste.modalities.live.providers.openai import parameters as openai_live
from celeste.modalities.segmentation.parameters import SegmentationParameter
from celeste.modalities.segmentation.providers.fal import parameters as fal
from celeste.modalities.text.parameters import TextParameter
from celeste.modalities.text.protocols.chatcompletions import parameters as chat
from celeste.modalities.text.protocols.chatcompletions.client import (
    ChatCompletionsTextClient,
    ChatCompletionsTextStream,
)
from celeste.modalities.text.protocols.openresponses import parameters as responses
from celeste.modalities.text.providers.anthropic import parameters as anthropic
from celeste.modalities.text.providers.cohere import parameters as cohere
from celeste.modalities.text.providers.google import parameters as google_text
from celeste.modalities.text.providers.groq import parameters as groq
from celeste.modalities.text.providers.meta import parameters as meta
from celeste.modalities.text.providers.mistral import parameters as mistral
from celeste.modalities.text.providers.moonshot import parameters as moonshot
from celeste.modalities.text.providers.openai import parameters as openai
from celeste.modalities.text.providers.xai import parameters as xai_text
from celeste.modalities.videos.parameters import VideoParameter
from celeste.modalities.videos.providers.byteplus import parameters as byteplus
from celeste.modalities.videos.providers.google import parameters as google_videos
from celeste.modalities.videos.providers.xai import parameters as xai
from celeste.models import Model
from celeste.parameters import ParameterMapper

GOOGLE_VERTEX = google_text.GOOGLE_VERTEX_PARAMETER_MAPPERS
GOOGLE_INTERACTIONS = google_text.GOOGLE_INTERACTIONS_PARAMETER_MAPPERS
IMAGES_VERTEX = google_images.GOOGLE_VERTEX_PARAMETER_MAPPERS
IMAGES_INTERACTIONS = google_images.GOOGLE_INTERACTIONS_PARAMETER_MAPPERS
IMAGES_OPENAI = openai_images.OPENAI_PARAMETER_MAPPERS
IMAGES_BYTEPLUS = byteplus_images.BYTEPLUS_PARAMETER_MAPPERS
AUDIO_GOOGLE = google_audio.GOOGLE_PARAMETER_MAPPERS
AUDIO_GROQ = groq_audio.GROQ_PARAMETER_MAPPERS
AUDIO_OPENAI = openai_audio.OPENAI_PARAMETER_MAPPERS
AUDIO_ELEVENLABS_STT = elevenlabs_audio.ELEVENLABS_SPEECH_TO_TEXT_PARAMETER_MAPPERS
AUDIO_MISTRAL = mistral_audio.MISTRAL_PARAMETER_MAPPERS
VIDEOS_VEO = google_videos.GOOGLE_VEO_PARAMETER_MAPPERS
VIDEOS_INTERACTIONS = google_videos.GOOGLE_INTERACTIONS_PARAMETER_MAPPERS
OPEN = openai.OPENAI_PARAMETER_MAPPERS
META = meta.META_PARAMETER_MAPPERS
RESPONSES = responses.OPENRESPONSES_PARAMETER_MAPPERS
TEXT_XAI = xai_text.XAI_PARAMETER_MAPPERS
MISTRAL = mistral.MISTRAL_PARAMETER_MAPPERS
CHAT = chat.CHATCOMPLETIONS_PARAMETER_MAPPERS
ANTHROPIC = anthropic.ANTHROPIC_PARAMETER_MAPPERS
COHERE = cohere.COHERE_PARAMETER_MAPPERS
MOONSHOT = moonshot.MOONSHOT_PARAMETER_MAPPERS
GROQ = groq.GROQ_PARAMETER_MAPPERS
BYTEPLUS = byteplus.BYTEPLUS_PARAMETER_MAPPERS
XAI = xai.XAI_PARAMETER_MAPPERS
BFL = bfl.BFL_PARAMETER_MAPPERS
TOPAZ = topazlabs.TOPAZLABS_PARAMETER_MAPPERS
FAL = fal.FAL_PARAMETER_MAPPERS
LIVE_GOOGLE = google_live.GOOGLE_PARAMETER_MAPPERS
LIVE_OPENAI = openai_live.OPENAI_PARAMETER_MAPPERS
T, IP, V, AP, SP = (
    TextParameter,
    ImageParameter,
    VideoParameter,
    AudioParameter,
    SegmentationParameter,
)
GC = ("generationConfig",)
TC = (*GC, "thinkingConfig")
IC = (*GC, "imageConfig")
GS = (*GC, "responseJsonSchema", "properties", "value", "type")
TF, RF = ("text", "format", "name"), ("response_format", "type")
MODEL = Model(id="wire-test", display_name="Wire test")
IMAGE = ImageArtifact(url="https://example.com/image.png")
LOCAL_IMAGE = ImageArtifact(data=b"frame", mime_type=ImageMimeType.PNG)


class Answer(BaseModel):
    value: int


class Event(BaseModel, strict=True):
    day: date


class Page[T](BaseModel):
    items: list[T]


ANSWERS = list[Answer]
A2, A3 = [Answer(value=2)], [Answer(value=3)]
W3 = {"items": [{"value": 3}]}


def _mapper(mappers: list[ParameterMapper[Any]], name: str) -> ParameterMapper[Any]:
    return next(mapper for mapper in mappers if mapper.name == name)


def _map(
    mappers: list[ParameterMapper[Any]],
    name: str,
    value: object,
    request: dict[str, Any] | None = None,
    model: Model = MODEL,
) -> dict[str, Any]:
    return _mapper(mappers, name).map(
        request if request is not None else {}, value, model
    )


def _at(data: dict[str, Any], path: tuple[str, ...]) -> Any:  # noqa: ANN401
    value: Any = data
    for key in path:
        value = value[key]
    return value


SCALAR_PARAMETER_CASES = [
    (
        LIVE_GOOGLE,
        LiveParameter.VOICE,
        "Kore",
        (*GC, "speechConfig", "voiceConfig", "prebuiltVoiceConfig", "voiceName"),
        "Kore",
    ),
    (
        LIVE_GOOGLE,
        LiveParameter.THINKING_LEVEL,
        "LOW",
        TC,
        {"thinkingLevel": "LOW"},
    ),
    (
        LIVE_GOOGLE,
        LiveParameter.TEMPERATURE,
        0.2,
        (*GC, "temperature"),
        0.2,
    ),
    (
        LIVE_GOOGLE,
        LiveParameter.MAX_TOKENS,
        80,
        (*GC, "maxOutputTokens"),
        80,
    ),
    (LIVE_GOOGLE, LiveParameter.SEED, 7, (*GC, "seed"), 7),
    (
        LIVE_GOOGLE,
        LiveParameter.REFERENCE_IMAGES,
        [LOCAL_IMAGE],
        ("clientContent", "turns"),
        [
            {
                "role": "user",
                "parts": [
                    {"inline_data": {"mime_type": "image/png", "data": "ZnJhbWU="}}
                ],
            }
        ],
    ),
    (
        LIVE_GOOGLE,
        LiveParameter.TOOLS,
        [{"name": "weather"}],
        ("tools",),
        [{"functionDeclarations": [{"name": "weather", "behavior": "NON_BLOCKING"}]}],
    ),
    (
        LIVE_OPENAI,
        LiveParameter.VOICE,
        "marin",
        ("audio", "output", "voice"),
        "marin",
    ),
    (
        LIVE_OPENAI,
        LiveParameter.AUDIO_FORMAT,
        "audio/pcm;rate=16000",
        ("audio", "format"),
        {"type": "audio/pcm", "rate": 16000},
    ),
    (
        LIVE_OPENAI,
        LiveParameter.TOOLS,
        [{"name": "weather"}],
        ("delegation",),
        {
            "type": "responses",
            "responses": {"tools": [{"type": "function", "name": "weather"}]},
        },
    ),
    (GOOGLE_VERTEX, T.TEMPERATURE, 0.2, (*GC, "temperature"), 0.2),
    (GOOGLE_VERTEX, T.MAX_TOKENS, 80, (*GC, "maxOutputTokens"), 80),
    (GOOGLE_VERTEX, T.SEED, 7, (*GC, "seed"), 7),
    (
        GOOGLE_VERTEX,
        T.THINKING_BUDGET,
        32,
        TC,
        {"thinkingBudget": 32, "includeThoughts": True},
    ),
    (
        GOOGLE_VERTEX,
        T.THINKING_LEVEL,
        "high",
        TC,
        {"thinkingLevel": "high", "includeThoughts": True},
    ),
    (IMAGES_VERTEX, IP.ASPECT_RATIO, "16:9", (*IC, "aspectRatio"), "16:9"),
    (IMAGES_VERTEX, IP.QUALITY, "2K", (*IC, "imageSize"), "2K"),
    (IMAGES_VERTEX, IP.BACKGROUND, "transparent", (*IC, "background"), "TRANSPARENT"),
    (
        IMAGES_VERTEX,
        IP.OUTPUT_FORMAT,
        "jpeg",
        (*IC, "imageOutputOptions", "mimeType"),
        ImageMimeType.JPEG,
    ),
    (IMAGES_VERTEX, IP.GROUNDING, True, ("tools",), [{"google_search": {}}]),
    (IMAGES_VERTEX, IP.GROUNDING, False, (), {}),
    (
        AUDIO_GOOGLE,
        AP.VOICE,
        "Kore",
        ("generation_config", "speech_config"),
        [{"voice": "Kore"}],
    ),
    (
        AUDIO_GOOGLE,
        AP.LANGUAGE,
        "en",
        ("generation_config", "speech_config"),
        [{"language": "en-US"}],
    ),
    (
        AUDIO_GOOGLE,
        AP.OUTPUT_FORMAT,
        AudioMimeType.MP3,
        ("response_format", "mime_type"),
        "audio/mp3",
    ),
    (VIDEOS_VEO, V.ASPECT_RATIO, "16:9", ("parameters", "aspectRatio"), "16:9"),
    (VIDEOS_VEO, V.RESOLUTION, "1080p", ("parameters", "resolution"), "1080p"),
    (VIDEOS_VEO, V.DURATION, 6, ("parameters", "durationSeconds"), 6),
    (
        VIDEOS_INTERACTIONS,
        V.ASPECT_RATIO,
        "9:16",
        ("response_format", "aspect_ratio"),
        "9:16",
    ),
    (
        VIDEOS_INTERACTIONS,
        V.RESOLUTION,
        "1080p",
        ("response_format", "resolution"),
        "1080p",
    ),
    (
        VIDEOS_INTERACTIONS,
        V.DURATION,
        5,
        ("response_format", "duration"),
        "5s",
    ),
    (
        VIDEOS_INTERACTIONS,
        V.FIRST_FRAME,
        LOCAL_IMAGE,
        ("generation_config", "video_config", "task"),
        "image_to_video",
    ),
    (
        VIDEOS_INTERACTIONS,
        V.REFERENCE_IMAGES,
        [LOCAL_IMAGE],
        ("generation_config", "video_config", "task"),
        "reference_to_video",
    ),
    (
        GOOGLE_INTERACTIONS,
        T.TEMPERATURE,
        0.2,
        ("generation_config", "temperature"),
        0.2,
    ),
    (
        GOOGLE_INTERACTIONS,
        T.MAX_TOKENS,
        80,
        ("generation_config", "max_output_tokens"),
        80,
    ),
    (GOOGLE_INTERACTIONS, T.SEED, 7, ("generation_config", "seed"), 7),
    (
        GOOGLE_INTERACTIONS,
        T.THINKING_LEVEL,
        "high",
        ("generation_config",),
        {"thinking_level": "high", "thinking_summaries": "auto"},
    ),
    (
        IMAGES_INTERACTIONS,
        IP.ASPECT_RATIO,
        "16:9",
        ("response_format", "aspect_ratio"),
        "16:9",
    ),
    (
        IMAGES_INTERACTIONS,
        IP.QUALITY,
        "2K",
        ("response_format", "image_size"),
        "2K",
    ),
    (
        IMAGES_INTERACTIONS,
        IP.BACKGROUND,
        "transparent",
        ("response_format", "background"),
        "transparent",
    ),
    (
        IMAGES_INTERACTIONS,
        IP.OUTPUT_FORMAT,
        "png",
        ("response_format", "mime_type"),
        ImageMimeType.PNG,
    ),
    (
        IMAGES_INTERACTIONS,
        IP.GROUNDING,
        True,
        ("tools",),
        [{"type": "google_search"}],
    ),
    (IMAGES_INTERACTIONS, IP.GROUNDING, False, (), {}),
    (OPEN, T.TEMPERATURE, 0.4, ("temperature",), 0.4),
    (OPEN, T.MAX_TOKENS, 90, ("max_output_tokens",), 90),
    (OPEN, T.THINKING_LEVEL, "high", ("reasoning", "effort"), "high"),
    (OPEN, T.VERBOSITY, "low", ("text", "verbosity"), "low"),
    (META, T.THINKING_LEVEL, "max", ("reasoning", "effort"), "max"),
    (CHAT, T.TEMPERATURE, 0.6, ("temperature",), 0.6),
    (CHAT, T.MAX_TOKENS, 100, ("max_tokens",), 100),
    (CHAT, T.THINKING_LEVEL, "high", ("reasoning_effort",), "high"),
    (MOONSHOT, T.TEMPERATURE, 0.4, ("temperature",), 0.4),
    (MOONSHOT, T.MAX_TOKENS, 120, ("max_completion_tokens",), 120),
    (MOONSHOT, T.THINKING_LEVEL, "max", ("reasoning_effort",), "max"),
    (GROQ, T.THINKING_LEVEL, "default", ("reasoning_effort",), "default"),
    (MISTRAL, T.SEED, 7, ("random_seed",), 7),
    (MISTRAL, T.SEED, 0, ("random_seed",), 0),
    (OPEN, T.PROMPT_CACHE_KEY, "thread-1", ("prompt_cache_key",), "thread-1"),
    (TEXT_XAI, T.PROMPT_CACHE_KEY, "thread-1", ("prompt_cache_key",), "thread-1"),
    (META, T.PROMPT_CACHE_KEY, "thread-1", ("prompt_cache_key",), "thread-1"),
    (RESPONSES, T.PROMPT_CACHE_KEY, "thread-1", ("prompt_cache_key",), "thread-1"),
    (MISTRAL, T.PROMPT_CACHE_KEY, "thread-1", ("prompt_cache_key",), "thread-1"),
    (MOONSHOT, T.PROMPT_CACHE_KEY, "thread-1", ("prompt_cache_key",), "thread-1"),
    (AUDIO_GROQ, AP.LANGUAGE, "en", ("language",), "en"),
    (AUDIO_GROQ, AP.PROMPT, "Celeste", ("prompt",), "Celeste"),
    (AUDIO_GROQ, AP.TEMPERATURE, 0.0, ("temperature",), 0.0),
    (AUDIO_OPENAI, AP.LANGUAGE, "en", ("language",), "en"),
    (AUDIO_OPENAI, AP.PROMPT, "Celeste", ("prompt",), "Celeste"),
    (AUDIO_OPENAI, AP.TEMPERATURE, 0.0, ("temperature",), 0.0),
    (AUDIO_ELEVENLABS_STT, AP.LANGUAGE, "en", ("language_code",), "en"),
    (AUDIO_ELEVENLABS_STT, AP.TEMPERATURE, 0.0, ("temperature",), 0.0),
    (AUDIO_MISTRAL, AP.LANGUAGE, "en", ("language",), "en"),
    (AUDIO_MISTRAL, AP.TEMPERATURE, 0.0, ("temperature",), 0.0),
    (XAI, V.FIRST_FRAME, IMAGE, ("image", "url"), IMAGE.url),
    (
        IMAGES_OPENAI,
        IP.REFERENCE_IMAGES,
        [IMAGE],
        ("images",),
        [{"image_url": IMAGE.url}],
    ),
    (
        IMAGES_OPENAI,
        IP.MASK,
        LOCAL_IMAGE,
        ("mask",),
        {"image_url": "data:image/png;base64,ZnJhbWU="},
    ),
    (IMAGES_BYTEPLUS, IP.OUTPUT_FORMAT, "jpeg", ("output_format",), "jpeg"),
    (IMAGES_BYTEPLUS, IP.BACKGROUND, "transparent", ("background",), "transparent"),
    (TOPAZ, IP.OUTPUT_WIDTH, 2048, ("output_width",), 2048),
    (TOPAZ, IP.OUTPUT_HEIGHT, 1536, ("output_height",), 1536),
    (TOPAZ, IP.OUTPUT_FORMAT, "jpeg", ("output_format",), "jpeg"),
    (TOPAZ, IP.CROP_TO_FILL, True, ("crop_to_fill",), True),
    (TOPAZ, IP.FACE_ENHANCEMENT, True, ("face_enhancement",), True),
    (TOPAZ, IP.FACE_ENHANCEMENT_STRENGTH, 0.5, ("face_enhancement_strength",), 0.5),
    (
        TOPAZ,
        IP.FACE_ENHANCEMENT_CREATIVITY,
        0.2,
        ("face_enhancement_creativity",),
        0.2,
    ),
    (TOPAZ, IP.SUBJECT_DETECTION, "all", ("subject_detection",), "all"),
    (TOPAZ, IP.SHARPEN, 0.3, ("sharpen",), 0.3),
    (TOPAZ, IP.DENOISE, 0.4, ("denoise",), 0.4),
    (TOPAZ, IP.STRENGTH, 0.8, ("strength",), 0.8),
    (TOPAZ, IP.FIX_COMPRESSION, 0.6, ("fix_compression",), 0.6),
    (TOPAZ, IP.RECOVERY_STRENGTH, 0.9, ("recovery_strength",), 0.9),
    (TOPAZ, IP.OPACITY, 1.0, ("opacity",), 1.0),
    (TOPAZ, IP.DEBLUR_STRENGTH, 0.5, ("deblur_strength",), 0.5),
    (TOPAZ, IP.DETAIL_STRENGTH, 6.0, ("detail_strength",), 6.0),
    (TOPAZ, IP.DENOISE_STRENGTH, 0.5, ("denoise_strength",), 0.5),
    (TOPAZ, IP.DECOMPRESSION_STRENGTH, 0.4, ("decompression_strength",), 0.4),
    (FAL, SP.MAX_MASKS, 5, ("max_masks",), 5),
    (FAL, SP.INCLUDE_SCORES, True, ("include_scores",), True),
    (FAL, SP.INCLUDE_BOXES, True, ("include_boxes",), True),
    (FAL, SP.RETURN_MULTIPLE_MASKS, True, ("return_multiple_masks",), True),
    (
        FAL,
        SP.POINT_PROMPTS,
        [{"x": 10, "y": 20, "label": 1}],
        ("point_prompts",),
        [{"x": 10, "y": 20, "label": 1}],
    ),
    (
        FAL,
        SP.BOX_PROMPTS,
        [{"x_min": 1, "y_min": 2, "x_max": 3, "y_max": 4}],
        ("box_prompts",),
        [{"x_min": 1, "y_min": 2, "x_max": 3, "y_max": 4}],
    ),
]


@pytest.mark.parametrize(
    ("mappers", "name", "value", "path", "expected", "model", "initial_request"),
    [(*case, MODEL, None) for case in SCALAR_PARAMETER_CASES]
    + [
        (
            IMAGES_INTERACTIONS,
            name,
            value,
            (),
            ConstraintViolationError,
            get_model("gemini-nano-banana-3", provider=Provider.GOOGLE),
            None,
        )
        for name, value in [(IP.BACKGROUND, "white"), (IP.OUTPUT_FORMAT, "webp")]
    ]
    + [
        (
            IMAGES_OPENAI,
            IP.REFERENCE_IMAGES,
            [IMAGE],
            ("images",),
            [{"image_url": "primary"}, {"image_url": IMAGE.url}],
            MODEL,
            {"images": [{"image_url": "primary"}]},
        ),
    ]
    + [
        (
            BFL,
            IP.ASPECT_RATIO,
            "520x512",
            (),
            {"width": 520, "height": 512},
            get_model(model_id, provider=Provider.BFL),
            None,
        )
        for model_id in (
            "flux-2-max",
            "flux-2-pro",
            "flux-2-pro-preview",
            "flux-2-flex",
            "flux-2-klein-4b",
            "flux-2-klein-9b",
            "flux-2-klein-9b-preview",
        )
    ]
    + [
        (
            BFL,
            IP.ASPECT_RATIO,
            "4:1",
            (),
            {"aspect_ratio": "4:1"},
            get_model(model_id, provider=Provider.BFL),
            None,
        )
        for model_id in ("flux-kontext-pro", "flux-kontext-max", "flux-pro-1.1-ultra")
    ]
    + [
        (
            BFL,
            IP.PROMPT_UPSAMPLING,
            value,
            (),
            {"disable_pup": not value},
            get_model(model_id, provider=Provider.BFL),
            None,
        )
        for model_id in ("flux-2-max", "flux-2-pro", "flux-2-pro-preview")
        for value in (False, True)
    ]
    + [
        (
            BFL,
            IP.PROMPT_UPSAMPLING,
            False,
            (),
            {"prompt_upsampling": False},
            get_model(model_id, provider=Provider.BFL),
            None,
        )
        for model_id in (
            "flux-2-flex",
            "flux-kontext-pro",
            "flux-kontext-max",
            "flux-pro-1.1-ultra",
            "flux-pro-1.1",
            "flux-dev",
        )
    ]
    + [
        (
            BFL,
            IP.PROMPT_UPSAMPLING,
            True,
            (),
            {},
            get_model(model_id, provider=Provider.BFL),
            None,
        )
        for model_id in (
            "flux-2-klein-4b",
            "flux-2-klein-9b",
            "flux-2-klein-9b-preview",
        )
    ]
    + [
        (
            BFL,
            IP.SAFETY_TOLERANCE,
            6,
            (),
            {"safety_tolerance": 6},
            get_model("flux-2-pro", provider=Provider.BFL),
            None,
        ),
        (
            BFL,
            IP.ASPECT_RATIO,
            "272x256",
            (),
            ConstraintViolationError,
            get_model("flux-dev", provider=Provider.BFL),
            None,
        ),
    ]
    + [
        (
            BFL,
            IP.REFERENCE_IMAGES,
            [IMAGE] * (total - int(editing)),
            (),
            {
                field: "primary" if editing else IMAGE.url,
                **{f"{field}_{n}": IMAGE.url for n in range(2, total + 1)},
            }
            if total == limit
            else ConstraintViolationError,
            get_model(model_id, provider=Provider.BFL),
            {field: "primary"} if editing else None,
        )
        for model_id, field, limit in (
            ("flux-2-pro", "input_image", 8),
            ("flux-2-klein-4b", "input_image", 5),
            ("flux-kontext-pro", "input_image", 4),
            ("flux-dev", "image_prompt", 1),
        )
        for editing in (False, True)
        for total in (limit, limit + 1)
    ]
    + [
        (
            BFL,
            IP.REFERENCE_IMAGES,
            [IMAGE] * (total - int(editing)),
            (),
            {
                "images": [
                    *["primary"] * int(editing),
                    *[IMAGE.url] * (total - int(editing)),
                ]
            }
            if total == 10
            else ConstraintViolationError,
            get_model("flux-3-image", provider=Provider.BFL),
            {"images": ["primary"]} if editing else None,
        )
        for editing in (False, True)
        for total in (10, 11)
    ],
)
def test_scalar_parameters_use_provider_wire_shape(
    mappers: list[ParameterMapper[Any]],
    name: str,
    value: object,
    path: tuple[str, ...],
    expected: object,
    model: Model,
    initial_request: dict[str, Any] | None,
) -> None:
    if isinstance(expected, type) and issubclass(expected, Exception):
        with pytest.raises(expected):
            _map(mappers, name, value, initial_request, model)
        return
    request = _map(mappers, name, value, initial_request, model)
    assert _at(request, path) == expected


@pytest.mark.parametrize(
    "mappers",
    [
        GOOGLE_VERTEX,
        IMAGES_VERTEX,
        IMAGES_INTERACTIONS,
        IMAGES_OPENAI,
        IMAGES_BYTEPLUS,
        AUDIO_GOOGLE,
        AUDIO_GROQ,
        AUDIO_OPENAI,
        AUDIO_ELEVENLABS_STT,
        AUDIO_MISTRAL,
        VIDEOS_VEO,
        VIDEOS_INTERACTIONS,
        OPEN,
        TEXT_XAI,
        META,
        RESPONSES,
        MISTRAL,
        CHAT,
        ANTHROPIC,
        MOONSHOT,
        GROQ,
        BYTEPLUS,
        XAI,
        BFL,
        TOPAZ,
        LIVE_GOOGLE,
        LIVE_OPENAI,
    ],
)
def test_none_omits_every_optional_parameter(
    mappers: list[ParameterMapper[Any]],
) -> None:
    assert all(mapper.map({}, None, MODEL) == {} for mapper in mappers)


@pytest.mark.parametrize(
    ("mappers", "schema", "wire", "path", "mapped", "parsed"),
    [
        (GOOGLE_VERTEX, Answer, '{"value":1}', GS, "integer", Answer(value=1)),
        (OPEN, ANSWERS, '{"items":[{"value":2}]}', TF, "answer_list", A2),
        (CHAT, ANSWERS, W3, RF, "json_object", A3),
        (GROQ, ANSWERS, W3, RF, "json_object", A3),
    ],
)
def test_structured_output_maps_and_parses_typed_results(
    mappers: list[ParameterMapper[Any]],
    schema: object,
    wire: object,
    path: tuple[str, ...],
    mapped: object,
    parsed: object,
) -> None:
    mapper = _mapper(mappers, T.OUTPUT_SCHEMA)
    assert _at(mapper.map({}, schema, MODEL), path) == mapped
    assert mapper.parse_output(wire, schema) == parsed


@pytest.mark.parametrize(
    ("schema", "expected"),
    [
        (Page[str], "response"),
        (list[Page[Answer]], "response_list"),
        (create_model("A" * 64), "a" * 64),
        (create_model("A" * 65), "response"),
    ],
)
def test_responses_format_name(schema: object, expected: str) -> None:
    assert _at(_map(OPEN, T.OUTPUT_SCHEMA, schema), TF) == expected


@pytest.mark.parametrize("mappers", [OPEN, CHAT, ANTHROPIC, COHERE, GOOGLE_VERTEX])
def test_strict_output_uses_json_validation(
    mappers: list[ParameterMapper[Any]],
) -> None:
    mapper = _mapper(mappers, T.OUTPUT_SCHEMA)
    wire = '{"day":"2026-12-18"}'

    assert mapper.parse_output(wire, Event) == Event.model_validate_json(wire)
    with pytest.raises(ValidationError):
        mapper.parse_output('{"day":"2026-02-30"}', Event)
    with pytest.raises(ValidationError):
        mapper.parse_output({"day": "2026-12-18"}, Event)


def test_json_output_accepts_unescaped_newlines() -> None:
    class Note(BaseModel, strict=True):
        text: str
        day: date

    mapper = _mapper(OPEN, T.OUTPUT_SCHEMA)
    wire = '{"text":"line one\nline two","day":"2026-12-18"}'
    assert mapper.parse_output(wire, Note) == Note(
        text="line one\nline two", day=date(2026, 12, 18)
    )


@pytest.mark.parametrize(
    ("mappers", "wire"),
    [
        (OPEN, '{"items":[{"day":"2026-12-18"}]}'),
        (COHERE, '{"items":[{"day":"2026-12-18"}]}'),
        (CHAT, '{"first":{"day":"2026-12-18"}}'),
        (ANTHROPIC, '[{"day":"2026-12-18"}]'),
    ],
)
def test_strict_list_output_preserves_json_dates(
    mappers: list[ParameterMapper[Any]], wire: str
) -> None:
    mapper = _mapper(mappers, T.OUTPUT_SCHEMA)
    assert mapper.parse_output(wire, list[Event]) == [Event(day=date(2026, 12, 18))]


@pytest.mark.parametrize(("mappers", "nested"), [(OPEN, False), (CHAT, True)])
def test_user_tools_use_protocol_function_shape(
    mappers: list[ParameterMapper[Any]], nested: bool
) -> None:
    mapped = _map(mappers, T.TOOLS, [{"name": "lookup", "parameters": Answer}])[
        "tools"
    ][0]
    function = mapped["function"] if nested else mapped
    assert mapped["type"] == "function"
    assert function["name"] == "lookup"
    assert function["parameters"]["properties"]["value"]["type"] == "integer"


def test_responses_preserves_native_tool_fields() -> None:
    function = {
        "type": "function",
        "name": "lookup",
        "strict": False,
        "parameters": {"type": "object"},
    }
    choice = {"type": "custom", "name": "translate"}
    tools = [function, {**choice, "format": {"type": "text"}}]
    assert _map(RESPONSES, T.TOOLS, tools)["tools"] == tools
    assert _map(RESPONSES, T.TOOL_CHOICE, choice)["tool_choice"] == choice


def test_google_media_precedes_text_content() -> None:
    request = {"contents": [{"parts": [{"text": "describe"}]}]}
    parts = _map(IMAGES_VERTEX, IP.REFERENCE_IMAGES, [IMAGE], request)["contents"][0][
        "parts"
    ]
    assert parts == [
        {"file_data": {"file_uri": IMAGE.url}},
        {"text": "describe"},
    ]


@pytest.mark.parametrize(
    ("mappers", "name", "request_body", "expected_input"),
    [
        (
            IMAGES_INTERACTIONS,
            IP.REFERENCE_IMAGES,
            {
                "input": [
                    {
                        "type": "user_input",
                        "content": [{"type": "text", "text": "describe"}],
                    }
                ]
            },
            [
                {
                    "type": "user_input",
                    "content": [
                        {"type": "image", "uri": IMAGE.url},
                        {"type": "text", "text": "describe"},
                    ],
                }
            ],
        ),
        (
            AUDIO_GOOGLE,
            AP.REFERENCE_IMAGES,
            {"input": "describe"},
            [
                {"type": "text", "text": "describe"},
                {"type": "image", "uri": IMAGE.url},
            ],
        ),
        (
            VIDEOS_INTERACTIONS,
            V.REFERENCE_IMAGES,
            {"input": "describe"},
            [
                {"type": "image", "uri": IMAGE.url},
                {"type": "text", "text": "describe"},
            ],
        ),
    ],
)
def test_google_interactions_media_joins_input_content(
    mappers: list[ParameterMapper[Any]],
    name: str,
    request_body: dict[str, Any],
    expected_input: list[dict[str, Any]],
) -> None:
    assert _map(mappers, name, [IMAGE], request_body)["input"] == expected_input


def test_google_veo_frames_land_in_instances() -> None:
    request = _map(VIDEOS_VEO, V.FIRST_FRAME, LOCAL_IMAGE)
    request = _map(VIDEOS_VEO, V.LAST_FRAME, LOCAL_IMAGE, request)
    request = _map(VIDEOS_VEO, V.REFERENCE_IMAGES, [LOCAL_IMAGE], request)

    instance = request["instances"][0]
    assert instance["image"]["bytesBase64Encoded"] == LOCAL_IMAGE.get_base64()
    assert instance["lastFrame"]["mimeType"] == "image/png"
    assert instance["referenceImages"][0]["referenceType"] == "asset"


def test_byteplus_video_options_preserve_prompt() -> None:
    model = get_model("dreamina-seedance-2-5-260628", provider=Provider.BYTEPLUS)
    request = {"content": [{"type": "text", "text": "A sunrise"}]}
    request = _map(BYTEPLUS, V.ASPECT_RATIO, "16:9", request, model)
    request = _map(BYTEPLUS, V.RESOLUTION, "1080p", request, model)
    request = _map(BYTEPLUS, V.DURATION, -1, request, model)

    assert request == {
        "content": [{"type": "text", "text": "A sunrise"}],
        "ratio": "16:9",
        "resolution": "1080p",
        "duration": -1,
    }


@pytest.mark.parametrize(
    ("name", "value", "role"),
    [
        (V.REFERENCE_IMAGES, [LOCAL_IMAGE], "reference_image"),
        (V.FIRST_FRAME, LOCAL_IMAGE, "first_frame"),
        (V.LAST_FRAME, LOCAL_IMAGE, "last_frame"),
    ],
)
def test_byteplus_images_have_semantic_roles(
    name: str, value: object, role: str
) -> None:
    image = _map(BYTEPLUS, name, value)["content"][0]
    assert image["role"] == role
    assert image["image_url"]["url"].startswith("data:image/png;base64,")


def test_bfl_reference_images_follow_primary_image_numbering() -> None:
    model = Model(id="flux-2-pro", display_name="Wire test")
    assert _map(BFL, IP.REFERENCE_IMAGES, [IMAGE], model=model) == {
        "input_image": IMAGE.url
    }
    assert _map(
        BFL,
        IP.REFERENCE_IMAGES,
        [IMAGE],
        {"input_image": "primary"},
        model,
    ) == {"input_image": "primary", "input_image_2": IMAGE.url}


def test_chat_completions_reasoning_fields() -> None:
    client = ChatCompletionsTextClient.model_construct()
    stream = object.__new__(ChatCompletionsTextStream)

    for field in ("reasoning_content", "reasoning"):
        assert client._parse_reasoning(
            {"choices": [{"message": {field: "thought"}}]}
        ) == ("thought", [])
        assert (
            stream._parse_chunk_reasoning(
                {
                    "object": "chat.completion.chunk",
                    "choices": [{"delta": {field: "thought"}}],
                }
            )
            == "thought"
        )
