"""BytePlus parameter mappers for videos."""

from celeste.parameters import ParameterMapper
from celeste.providers.byteplus.videos.parameters import (
    DurationMapper as _DurationMapper,
    FirstFrameMapper as _FirstFrameMapper,
    LastFrameMapper as _LastFrameMapper,
    RatioMapper as _RatioMapper,
    ReferenceImagesMapper as _ReferenceImagesMapper,
    ResolutionMapper as _ResolutionMapper,
)
from celeste.types import VideoContent

from ...parameters import VideoParameter


class AspectRatioMapper(_RatioMapper):
    """Map aspect_ratio to BytePlus's ratio parameter."""

    name = VideoParameter.ASPECT_RATIO


class ResolutionMapper(_ResolutionMapper):
    """Map resolution to BytePlus's resolution parameter."""

    name = VideoParameter.RESOLUTION


class DurationMapper(_DurationMapper):
    """Map duration to BytePlus's duration parameter."""

    name = VideoParameter.DURATION


class ReferenceImagesMapper(_ReferenceImagesMapper):
    """Map reference_images to BytePlus content array."""

    name = VideoParameter.REFERENCE_IMAGES


class FirstFrameMapper(_FirstFrameMapper):
    """Map first_frame to BytePlus content array."""

    name = VideoParameter.FIRST_FRAME


class LastFrameMapper(_LastFrameMapper):
    """Map last_frame to BytePlus content array."""

    name = VideoParameter.LAST_FRAME


BYTEPLUS_PARAMETER_MAPPERS: list[ParameterMapper[VideoContent]] = [
    AspectRatioMapper(),
    ResolutionMapper(),
    DurationMapper(),
    ReferenceImagesMapper(),
    FirstFrameMapper(),
    LastFrameMapper(),
]

__all__ = ["BYTEPLUS_PARAMETER_MAPPERS"]
