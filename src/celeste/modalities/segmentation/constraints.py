"""Segmentation parameter constraints."""

from typing import ClassVar

from pydantic import TypeAdapter, ValidationError

from celeste.constraints import Constraint
from celeste.exceptions import ConstraintViolationError

from .parameters import BoxPrompt, PointPrompt


class _VisualPromptsConstraint[Prompt](Constraint):
    """Validate visual prompts against the declared parameter schema."""

    _adapter: ClassVar[TypeAdapter]

    def __call__(self, value: list[Prompt]) -> list[Prompt]:
        """Preserve the original prompts, including optional object identifiers."""
        try:
            self._adapter.validate_python(value, strict=True)
        except ValidationError as exc:
            raise ConstraintViolationError(str(exc)) from exc
        return value


class PointPromptsConstraint(_VisualPromptsConstraint[PointPrompt]):
    """Point coordinates and foreground or background labels."""

    _adapter = TypeAdapter(list[PointPrompt])


class BoxPromptsConstraint(_VisualPromptsConstraint[BoxPrompt]):
    """Bounding boxes in pixel coordinates."""

    _adapter = TypeAdapter(list[BoxPrompt])


__all__ = ["BoxPromptsConstraint", "PointPromptsConstraint"]
