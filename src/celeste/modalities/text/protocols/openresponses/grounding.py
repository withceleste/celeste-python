"""OpenResponses text grounding helpers."""

from typing import Any

from celeste.grounding import Grounding
from celeste.protocols.openresponses.tools import parse_annotations

from ...grounding import map_url_citation_annotations


def parse_grounding(output: list[dict[str, Any]]) -> Grounding | None:
    """Collect search actions alongside citations in the joined text."""
    grounding = map_url_citation_annotations(parse_annotations(output)) or Grounding()
    for item in output:
        if item.get("type") == "web_search_call":
            action = item.get("action") or {}
            queries = action.get("queries") or [action.get("query")]
            grounding.queries.extend(
                query for query in queries if isinstance(query, str)
            )
    return grounding if grounding.queries or grounding.citations else None


__all__ = ["parse_grounding"]
