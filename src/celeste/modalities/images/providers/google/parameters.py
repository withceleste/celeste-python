"""Google parameter mappers for images modality."""

from celeste.parameters import ParameterMapper
from celeste.providers.google.generate_content.parameters import (
    AspectRatioMapper as _VertexAspectRatioMapper,
    BackgroundMapper as _VertexBackgroundMapper,
    GoogleSearchMapper as _VertexGoogleSearchMapper,
    ImageMimeTypeMapper as _VertexImageMimeTypeMapper,
    ImageSizeMapper as _VertexImageSizeMapper,
    MediaContentMapper as _VertexMediaContentMapper,
    ThinkingLevelMapper as _VertexThinkingLevelMapper,
)
from celeste.providers.google.interactions.parameters import (
    AspectRatioMapper as _InteractionsAspectRatioMapper,
    BackgroundMapper as _InteractionsBackgroundMapper,
    GoogleSearchMapper as _InteractionsGoogleSearchMapper,
    ImageMimeTypeMapper as _InteractionsImageMimeTypeMapper,
    ImageSizeMapper as _InteractionsImageSizeMapper,
    MediaContentMapper as _InteractionsMediaContentMapper,
    ThinkingLevelMapper as _InteractionsThinkingLevelMapper,
)
from celeste.types import ImageContent

from ...parameters import ImageParameter


class VertexAspectRatioMapper(_VertexAspectRatioMapper[ImageContent]):
    """Map aspect_ratio to Vertex generationConfig.imageConfig.aspectRatio."""

    name = ImageParameter.ASPECT_RATIO


class VertexQualityMapper(_VertexImageSizeMapper[ImageContent]):
    """Map quality to Vertex generationConfig.imageConfig.imageSize."""

    name = ImageParameter.QUALITY


class VertexBackgroundMapper(_VertexBackgroundMapper):
    """Map background to Vertex generationConfig.imageConfig.background."""

    name = ImageParameter.BACKGROUND


class VertexOutputFormatMapper(_VertexImageMimeTypeMapper):
    """Map output_format to Vertex imageOutputOptions.mimeType."""

    name = ImageParameter.OUTPUT_FORMAT


class VertexReferenceImagesMapper(_VertexMediaContentMapper[ImageContent]):
    """Map reference_images to Vertex contents.parts."""

    name = ImageParameter.REFERENCE_IMAGES


class VertexThinkingLevelMapper(_VertexThinkingLevelMapper[ImageContent]):
    """Map thinking_level to Vertex generationConfig.thinkingConfig.thinkingLevel."""

    name = ImageParameter.THINKING_LEVEL


class VertexGroundingMapper(_VertexGoogleSearchMapper[ImageContent]):
    """Map grounding to a Vertex tools google_search entry."""

    name = ImageParameter.GROUNDING


GOOGLE_VERTEX_PARAMETER_MAPPERS: list[ParameterMapper[ImageContent]] = [
    VertexAspectRatioMapper(),
    VertexQualityMapper(),
    VertexBackgroundMapper(),
    VertexOutputFormatMapper(),
    VertexReferenceImagesMapper(),
    VertexThinkingLevelMapper(),
    VertexGroundingMapper(),
]


class InteractionsAspectRatioMapper(_InteractionsAspectRatioMapper[ImageContent]):
    """Map aspect_ratio to Google Interactions response_format.aspect_ratio."""

    name = ImageParameter.ASPECT_RATIO


class InteractionsQualityMapper(_InteractionsImageSizeMapper):
    """Map quality to Google Interactions response_format.image_size."""

    name = ImageParameter.QUALITY


class InteractionsBackgroundMapper(_InteractionsBackgroundMapper):
    """Map background to Google Interactions response_format.background."""

    name = ImageParameter.BACKGROUND


class InteractionsOutputFormatMapper(_InteractionsImageMimeTypeMapper):
    """Map output_format to Google Interactions response_format.mime_type."""

    name = ImageParameter.OUTPUT_FORMAT


class InteractionsReferenceImagesMapper(_InteractionsMediaContentMapper[ImageContent]):
    """Map reference_images to Google Interactions input content."""

    name = ImageParameter.REFERENCE_IMAGES


class InteractionsThinkingLevelMapper(_InteractionsThinkingLevelMapper[ImageContent]):
    """Map thinking_level to Google Interactions generation_config.thinking_level."""

    name = ImageParameter.THINKING_LEVEL


class InteractionsGroundingMapper(_InteractionsGoogleSearchMapper):
    """Map grounding to a Google Interactions tools google_search entry."""

    name = ImageParameter.GROUNDING


GOOGLE_INTERACTIONS_PARAMETER_MAPPERS: list[ParameterMapper[ImageContent]] = [
    InteractionsAspectRatioMapper(),
    InteractionsQualityMapper(),
    InteractionsBackgroundMapper(),
    InteractionsOutputFormatMapper(),
    InteractionsReferenceImagesMapper(),
    InteractionsThinkingLevelMapper(),
    InteractionsGroundingMapper(),
]


__all__ = [
    "GOOGLE_INTERACTIONS_PARAMETER_MAPPERS",
    "GOOGLE_VERTEX_PARAMETER_MAPPERS",
]
