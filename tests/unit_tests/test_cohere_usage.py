"""Cohere token usage and billing data."""

from celeste.modalities.text.providers.cohere.client import CohereTextStream
from tests.unit_tests.conftest import async_iter


async def test_cohere_stream_keeps_billing_separate_from_tokens() -> None:
    usage = {
        "billed_units": {"input_tokens": 40, "output_tokens": 2},
        "tokens": {"input_tokens": 1522, "output_tokens": 16},
    }
    stream = CohereTextStream(
        async_iter(
            [
                {
                    "type": "message-end",
                    "delta": {"finish_reason": "COMPLETE", "usage": usage},
                },
            ]
        )
    )
    async for _ in stream:
        pass

    out = stream.output
    assert out.usage.input_tokens == 1522
    assert out.usage.output_tokens == 16
    assert out.usage.total_tokens == 1538
    assert out.metadata["raw_response"]["usage"] == usage
