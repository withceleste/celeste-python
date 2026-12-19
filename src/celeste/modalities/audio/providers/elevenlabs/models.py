"""ElevenLabs models for audio modality."""

from celeste.constraints import AudioConstraint, Choice, Range
from celeste.core import Modality, Operation, Provider
from celeste.mime_types import AudioMimeType
from celeste.models import Model

from ...constraints import VoiceConstraint
from ...languages import Language
from ...parameters import AudioParameter
from .voices import ELEVENLABS_VOICES

# Valid output formats for ElevenLabs API
ELEVENLABS_OUTPUT_FORMATS = [
    "mp3_22050_32",
    "mp3_24000_48",
    "mp3_44100_32",
    "mp3_44100_64",
    "mp3_44100_96",
    "mp3_44100_128",
    "mp3_44100_192",
    "pcm_8000",
    "pcm_16000",
    "pcm_22050",
    "pcm_24000",
    "pcm_32000",
    "pcm_44100",
    "pcm_48000",
    "ulaw_8000",
    "alaw_8000",
    "wav_8000",
    "wav_16000",
    "wav_22050",
    "wav_24000",
    "wav_32000",
    "wav_44100",
    "wav_48000",
    "opus_48000_32",
    "opus_48000_64",
    "opus_48000_96",
    "opus_48000_128",
    "opus_48000_192",
]

_TTS_V2_5_LANGUAGES = [
    Language.ARABIC,
    Language.BULGARIAN,
    Language.CHINESE,
    Language.CROATIAN,
    Language.CZECH,
    Language.DANISH,
    Language.DUTCH,
    Language.ENGLISH,
    Language.FILIPINO,
    Language.FINNISH,
    Language.FRENCH,
    Language.GERMAN,
    Language.GREEK,
    Language.HINDI,
    Language.HUNGARIAN,
    Language.INDONESIAN,
    Language.ITALIAN,
    Language.JAPANESE,
    Language.KOREAN,
    Language.MALAY,
    Language.NORWEGIAN,
    Language.POLISH,
    Language.PORTUGUESE,
    Language.ROMANIAN,
    Language.RUSSIAN,
    Language.SLOVAK,
    Language.SPANISH,
    Language.SWEDISH,
    Language.TAMIL,
    Language.TURKISH,
    Language.UKRAINIAN,
    Language.VIETNAMESE,
]

_SCRIBE_MIME_TYPES = [
    AudioMimeType.AAC,
    AudioMimeType.AIFF,
    AudioMimeType.FLAC,
    AudioMimeType.MP3,
    AudioMimeType.M4A,
    AudioMimeType.OGG,
    AudioMimeType.WAV,
    AudioMimeType.WEBM,
]

_SCRIBE_CONSTRAINTS = {
    AudioParameter.AUDIO: AudioConstraint(supported_mime_types=_SCRIBE_MIME_TYPES),
    AudioParameter.TEMPERATURE: Range(min=0.0, max=2.0),
}

ELEVENLABS_TTS_MODELS: list[Model] = [
    Model(
        id="eleven_v4",
        provider=Provider.ELEVENLABS,
        display_name="Eleven v4",
        streaming=True,
        operations={Modality.AUDIO: {Operation.SPEAK}},
        parameter_constraints={
            AudioParameter.VOICE: VoiceConstraint(voices=ELEVENLABS_VOICES),
            AudioParameter.OUTPUT_FORMAT: Choice(options=ELEVENLABS_OUTPUT_FORMATS),
        },
    ),
    Model(
        id="eleven_v4_turbo",
        provider=Provider.ELEVENLABS,
        display_name="Eleven v4 Turbo",
        streaming=True,
        operations={Modality.AUDIO: {Operation.SPEAK}},
        parameter_constraints={
            AudioParameter.VOICE: VoiceConstraint(voices=ELEVENLABS_VOICES),
            AudioParameter.OUTPUT_FORMAT: Choice(options=ELEVENLABS_OUTPUT_FORMATS),
        },
    ),
    Model(
        id="eleven_v3",
        provider=Provider.ELEVENLABS,
        display_name="Eleven v3",
        streaming=True,
        operations={Modality.AUDIO: {Operation.SPEAK}},
        parameter_constraints={
            AudioParameter.VOICE: VoiceConstraint(voices=ELEVENLABS_VOICES),
            AudioParameter.SPEED: Range(min=0.7, max=1.2),
            AudioParameter.OUTPUT_FORMAT: Choice(options=ELEVENLABS_OUTPUT_FORMATS),
        },
    ),
    Model(
        id="eleven_multilingual_v2",
        provider=Provider.ELEVENLABS,
        display_name="Eleven Multilingual v2",
        streaming=True,
        operations={Modality.AUDIO: {Operation.SPEAK}},
        parameter_constraints={
            AudioParameter.VOICE: VoiceConstraint(voices=ELEVENLABS_VOICES),
            AudioParameter.SPEED: Range(min=0.7, max=1.2),
            AudioParameter.OUTPUT_FORMAT: Choice(options=ELEVENLABS_OUTPUT_FORMATS),
        },
    ),
    Model(
        id="eleven_turbo_v2_5",
        provider=Provider.ELEVENLABS,
        display_name="Eleven Turbo v2.5",
        streaming=True,
        operations={Modality.AUDIO: {Operation.SPEAK}},
        parameter_constraints={
            AudioParameter.VOICE: VoiceConstraint(voices=ELEVENLABS_VOICES),
            AudioParameter.SPEED: Range(min=0.7, max=1.2),
            AudioParameter.LANGUAGE: Choice(options=_TTS_V2_5_LANGUAGES),
            AudioParameter.OUTPUT_FORMAT: Choice(options=ELEVENLABS_OUTPUT_FORMATS),
        },
    ),
    Model(
        id="eleven_turbo_v2",
        provider=Provider.ELEVENLABS,
        display_name="Eleven Turbo v2",
        streaming=True,
        operations={Modality.AUDIO: {Operation.SPEAK}},
        parameter_constraints={
            AudioParameter.VOICE: VoiceConstraint(voices=ELEVENLABS_VOICES),
            AudioParameter.SPEED: Range(min=0.7, max=1.2),
            AudioParameter.OUTPUT_FORMAT: Choice(options=ELEVENLABS_OUTPUT_FORMATS),
        },
    ),
    Model(
        id="eleven_flash_v2_5",
        provider=Provider.ELEVENLABS,
        display_name="Eleven Flash v2.5",
        streaming=True,
        operations={Modality.AUDIO: {Operation.SPEAK}},
        parameter_constraints={
            AudioParameter.VOICE: VoiceConstraint(voices=ELEVENLABS_VOICES),
            AudioParameter.SPEED: Range(min=0.7, max=1.2),
            AudioParameter.LANGUAGE: Choice(options=_TTS_V2_5_LANGUAGES),
            AudioParameter.OUTPUT_FORMAT: Choice(options=ELEVENLABS_OUTPUT_FORMATS),
        },
    ),
    Model(
        id="eleven_flash_v2",
        provider=Provider.ELEVENLABS,
        display_name="Eleven Flash v2",
        streaming=True,
        operations={Modality.AUDIO: {Operation.SPEAK}},
        parameter_constraints={
            AudioParameter.VOICE: VoiceConstraint(voices=ELEVENLABS_VOICES),
            AudioParameter.SPEED: Range(min=0.7, max=1.2),
            AudioParameter.OUTPUT_FORMAT: Choice(options=ELEVENLABS_OUTPUT_FORMATS),
        },
    ),
]

ELEVENLABS_STT_MODELS: list[Model] = [
    Model(
        id="scribe_v3",
        provider=Provider.ELEVENLABS,
        display_name="Scribe v3",
        streaming=False,
        operations={Modality.AUDIO: {Operation.TRANSCRIBE}},
        parameter_constraints=_SCRIBE_CONSTRAINTS,
    ),
    Model(
        id="scribe_v2_medical",
        provider=Provider.ELEVENLABS,
        display_name="Scribe v2 Medical",
        streaming=False,
        operations={Modality.AUDIO: {Operation.TRANSCRIBE}},
        parameter_constraints=_SCRIBE_CONSTRAINTS,
    ),
    Model(
        id="scribe_v2",
        provider=Provider.ELEVENLABS,
        display_name="Scribe v2",
        streaming=False,
        operations={Modality.AUDIO: {Operation.TRANSCRIBE}},
        parameter_constraints=_SCRIBE_CONSTRAINTS,
    ),
    Model(
        id="scribe_v1",
        provider=Provider.ELEVENLABS,
        display_name="Scribe v1",
        streaming=False,
        operations={Modality.AUDIO: {Operation.TRANSCRIBE}},
        parameter_constraints=_SCRIBE_CONSTRAINTS,
    ),
]

MODELS: list[Model] = [
    *ELEVENLABS_TTS_MODELS,
    *ELEVENLABS_STT_MODELS,
]
