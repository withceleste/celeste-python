"""OpenAI voice definitions for live modality."""

from celeste.core import Provider
from celeste.modalities.audio.voices import Voice

# gpt-live-1 has its own audio.output.voice enum, including voices absent from TTS.
# Source: https://developers.openai.com/api/reference/resources/live/primary-websocket
OPENAI_LIVE_VOICES = [
    Voice(
        id=voice_id,
        provider=Provider.OPENAI,
        name=voice_id.title(),
    )
    for voice_id in (
        "aabha",
        "alloy",
        "ash",
        "bailin",
        "ballad",
        "beacon",
        "bossa",
        "brise",
        "calandria",
        "cedar",
        "cinder",
        "compas",
        "coral",
        "delta",
        "destello",
        "echo",
        "flitz",
        "gleam",
        "halo",
        "harema",
        "hornero",
        "juni",
        "lino",
        "luciernaga",
        "marin",
        "meridian",
        "nader",
        "nira",
        "noeul",
        "nuri",
        "orkun",
        "pearl",
        "quartz",
        "ripple",
        "sage",
        "sandeul",
        "senda",
        "shida",
        "shimmer",
        "sillage",
        "stone",
        "tanyang",
        "tempo",
        "verse",
        "vesper",
        "willow",
        "yaz",
        "yomna",
    )
]

__all__ = ["OPENAI_LIVE_VOICES"]
