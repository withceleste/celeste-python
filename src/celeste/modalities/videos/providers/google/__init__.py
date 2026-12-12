"""Google provider for videos modality."""

from .client import GoogleVideosBackendSelector
from .models import MODELS

__all__ = ["MODELS", "GoogleVideosBackendSelector"]
