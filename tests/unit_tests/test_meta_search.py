"""Meta search request composition."""

from celeste import Modality, create_client
from celeste.auth import NoAuth
from celeste.modalities.text.io import TextInput
from celeste.tools import WebSearch


def test_search_preserves_caller_include_list() -> None:
    client = create_client(Modality.TEXT, model="muse-wonder-1.0", auth=NoAuth())
    include: list[str] = []
    request = client._build_request(
        TextInput(prompt="Search"), tools=[WebSearch()], extra_body={"include": include}
    )
    assert request["include"] == ["web_search_call.results"]
    assert include == []
