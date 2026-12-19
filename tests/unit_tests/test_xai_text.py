"""xAI Responses text input."""

import pytest

from celeste import Modality, create_client
from celeste.auth import NoAuth
from celeste.modalities.text.io import TextInput


def test_xai_distinguishes_missing_input_from_explicit_prompt() -> None:
    client = create_client(Modality.TEXT, model="grok-3-mini", auth=NoAuth())
    with pytest.raises(ValueError):
        client._init_request(TextInput())
    assert client._init_request(TextInput(prompt="Hello")) == {"input": "Hello"}
