"""Google models for images modality."""

from celeste.constraints import Bool, Choice, ImagesConstraint
from celeste.core import Modality, Operation, Provider
from celeste.models import Model

from ...parameters import ImageParameter

MODELS: list[Model] = [
    Model(
        id="gemini-2.5-flash-image",
        provider=Provider.GOOGLE,
        display_name="Gemini 2.5 Flash Image",
        operations={Modality.IMAGES: {Operation.GENERATE, Operation.EDIT}},
        parameter_constraints={
            ImageParameter.ASPECT_RATIO: Choice(
                options=[
                    "1:1",
                    "2:3",
                    "3:2",
                    "3:4",
                    "4:3",
                    "4:5",
                    "5:4",
                    "9:16",
                    "16:9",
                    "21:9",
                ]
            ),
        },
    ),
    Model(
        id="gemini-3-pro-image",
        provider=Provider.GOOGLE,
        display_name="Nano Banana Pro",
        operations={Modality.IMAGES: {Operation.GENERATE, Operation.EDIT}},
        parameter_constraints={
            ImageParameter.ASPECT_RATIO: Choice(
                options=[
                    "1:1",
                    "1:4",
                    "1:8",
                    "2:3",
                    "3:2",
                    "3:4",
                    "4:1",
                    "4:3",
                    "4:5",
                    "5:4",
                    "8:1",
                    "9:16",
                    "16:9",
                    "21:9",
                ]
            ),
            ImageParameter.QUALITY: Choice(options=["1K", "2K", "4K"]),
            ImageParameter.REFERENCE_IMAGES: ImagesConstraint(max_count=14),
            ImageParameter.THINKING_LEVEL: Choice(options=["minimal", "high"]),
            ImageParameter.GROUNDING: Bool(),
        },
    ),
    Model(
        id="gemini-3.1-flash-image",
        provider=Provider.GOOGLE,
        display_name="Nano Banana 2",
        operations={Modality.IMAGES: {Operation.GENERATE, Operation.EDIT}},
        parameter_constraints={
            ImageParameter.ASPECT_RATIO: Choice(
                options=[
                    "1:1",
                    "1:4",
                    "1:8",
                    "2:3",
                    "3:2",
                    "3:4",
                    "4:1",
                    "4:3",
                    "4:5",
                    "5:4",
                    "8:1",
                    "9:16",
                    "16:9",
                    "21:9",
                ]
            ),
            ImageParameter.QUALITY: Choice(options=["512", "1K", "2K", "4K"]),
            ImageParameter.REFERENCE_IMAGES: ImagesConstraint(max_count=14),
            ImageParameter.THINKING_LEVEL: Choice(options=["minimal", "high"]),
            ImageParameter.GROUNDING: Bool(),
        },
    ),
    Model(
        id="gemini-3.1-flash-lite-image",
        provider=Provider.GOOGLE,
        display_name="Nano Banana 2 Lite",
        operations={Modality.IMAGES: {Operation.GENERATE, Operation.EDIT}},
        parameter_constraints={
            ImageParameter.ASPECT_RATIO: Choice(
                options=[
                    "1:1",
                    "1:4",
                    "1:8",
                    "2:3",
                    "3:2",
                    "3:4",
                    "4:1",
                    "4:3",
                    "4:5",
                    "5:4",
                    "8:1",
                    "9:16",
                    "16:9",
                    "21:9",
                ]
            ),
            ImageParameter.QUALITY: Choice(options=["512", "1K"]),
            ImageParameter.REFERENCE_IMAGES: ImagesConstraint(max_count=14),
            ImageParameter.THINKING_LEVEL: Choice(options=["minimal", "high"]),
        },
    ),
    Model(
        id="gemini-nano-banana-2.1",
        provider=Provider.GOOGLE,
        display_name="Nano Banana 2.1",
        operations={Modality.IMAGES: {Operation.GENERATE, Operation.EDIT}},
        parameter_constraints={
            ImageParameter.ASPECT_RATIO: Choice(
                options=[
                    "1:1",
                    "1:4",
                    "1:8",
                    "2:3",
                    "3:2",
                    "3:4",
                    "4:1",
                    "4:3",
                    "4:5",
                    "5:4",
                    "8:1",
                    "9:16",
                    "16:9",
                    "21:9",
                ]
            ),
            ImageParameter.QUALITY: Choice(options=["1K", "2K", "4K"]),
            ImageParameter.REFERENCE_IMAGES: ImagesConstraint(max_count=14),
            ImageParameter.THINKING_LEVEL: Choice(
                options=["minimal", "medium", "high"]
            ),
            ImageParameter.GROUNDING: Bool(),
        },
    ),
    Model(
        id="gemini-nano-banana-3",
        provider=Provider.GOOGLE,
        display_name="Nano Banana 3",
        operations={Modality.IMAGES: {Operation.GENERATE, Operation.EDIT}},
        parameter_constraints={
            ImageParameter.ASPECT_RATIO: Choice(
                options=[
                    "1:1",
                    "1:4",
                    "1:8",
                    "2:3",
                    "3:2",
                    "3:4",
                    "4:1",
                    "4:3",
                    "4:5",
                    "5:4",
                    "8:1",
                    "9:16",
                    "16:9",
                    "21:9",
                ]
            ),
            ImageParameter.QUALITY: Choice(options=["1K", "2K", "4K", "8K"]),
            ImageParameter.BACKGROUND: Choice(
                options=["auto", "transparent", "opaque"]
            ),
            ImageParameter.OUTPUT_FORMAT: Choice(options=["png", "jpeg"]),
            ImageParameter.REFERENCE_IMAGES: ImagesConstraint(max_count=14),
            ImageParameter.THINKING_LEVEL: Choice(
                options=["minimal", "medium", "high"]
            ),
            ImageParameter.GROUNDING: Bool(),
        },
    ),
]

__all__ = ["MODELS"]
