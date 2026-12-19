"""Segmentation parameter constraints."""

from celeste.constraints import Constraint
from celeste.exceptions import ConstraintViolationError

from .parameters import BoxPrompt, PointPrompt


class VisualPromptsConstraint(Constraint):
    """A list of point or box prompts for visual segmentation."""

    def __call__(
        self, value: list[PointPrompt] | list[BoxPrompt]
    ) -> list[PointPrompt] | list[BoxPrompt]:
        """Preserve each prompt and its optional object identifier."""
        if not isinstance(value, list) or not all(
            isinstance(item, dict) for item in value
        ):
            msg = "Expected a list of visual prompts"
            raise ConstraintViolationError(msg)
        return value


__all__ = ["VisualPromptsConstraint"]
