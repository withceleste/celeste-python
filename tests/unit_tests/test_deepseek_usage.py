"""DeepSeek reports prompt cache hits in both usage formats."""

import pytest

from celeste.providers.deepseek.chat.client import DeepSeekChatClient
from celeste.providers.deepseek.chat.streaming import DeepSeekChatStream


@pytest.mark.parametrize(("details", "expected"), [({}, 12), ({"cached_tokens": 0}, 0)])
def test_cache_hits_in_unary_and_streaming(
    details: dict[str, int], expected: int
) -> None:
    usage = {"prompt_cache_hit_tokens": 12, "prompt_tokens_details": details}
    stream = object.__new__(DeepSeekChatStream)
    mapped = DeepSeekChatClient.map_usage_fields(usage)

    assert mapped["cached_tokens"] == expected
    assert stream._parse_chunk_usage({"usage": usage}) == mapped
