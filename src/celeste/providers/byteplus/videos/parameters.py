"""BytePlus Videos API parameter mappers."""

from typing import Any

from celeste.models import Model
from celeste.parameters import FieldMapper, ParameterMapper
from celeste.types import VideoContent
from celeste.utils import build_data_url


class DurationMapper(FieldMapper[VideoContent]):
    """Map duration to BytePlus duration field."""

    field = "duration"


class ResolutionMapper(FieldMapper[VideoContent]):
    """Map resolution to BytePlus resolution field."""

    field = "resolution"


class RatioMapper(FieldMapper[VideoContent]):
    """Map aspect_ratio to BytePlus ratio field."""

    field = "ratio"


class ReferenceImagesMapper(ParameterMapper[VideoContent]):
    """Map reference_images to BytePlus content array format.

    Adds images with role="reference_image" to the content array.
    """

    def map(
        self, request: dict[str, Any], value: object, model: Model
    ) -> dict[str, Any]:
        """Transform reference_images into provider request."""
        validated_value = self._validate_value(value, model)
        if validated_value is None:
            return request

        content = request.setdefault("content", [])
        for img in validated_value:
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": build_data_url(img)},
                    "role": "reference_image",
                }
            )

        return request


class FirstFrameMapper(ParameterMapper[VideoContent]):
    """Map first_frame to BytePlus content array format.

    Adds image with role="first_frame" to the content array.
    """

    def map(
        self, request: dict[str, Any], value: object, model: Model
    ) -> dict[str, Any]:
        """Transform first_frame into provider request."""
        validated_value = self._validate_value(value, model)
        if validated_value is None:
            return request

        content = request.setdefault("content", [])
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": build_data_url(validated_value)},
                "role": "first_frame",
            }
        )

        return request


class LastFrameMapper(ParameterMapper[VideoContent]):
    """Map last_frame to BytePlus content array format.

    Adds image with role="last_frame" to the content array.
    """

    def map(
        self, request: dict[str, Any], value: object, model: Model
    ) -> dict[str, Any]:
        """Transform last_frame into provider request."""
        validated_value = self._validate_value(value, model)
        if validated_value is None:
            return request

        content = request.setdefault("content", [])
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": build_data_url(validated_value)},
                "role": "last_frame",
            }
        )

        return request


__all__ = [
    "DurationMapper",
    "FirstFrameMapper",
    "LastFrameMapper",
    "RatioMapper",
    "ReferenceImagesMapper",
    "ResolutionMapper",
]
