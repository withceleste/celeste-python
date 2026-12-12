"""ElevenLabs Speech-to-Text API parameter mappers."""

from celeste.parameters import FieldMapper


class LanguageCodeMapper[Content](FieldMapper[Content]):
    """Map language to ElevenLabs language_code field."""

    field = "language_code"


class TemperatureMapper[Content](FieldMapper[Content]):
    """Map temperature to ElevenLabs transcription temperature field."""

    field = "temperature"


__all__ = [
    "LanguageCodeMapper",
    "TemperatureMapper",
]
