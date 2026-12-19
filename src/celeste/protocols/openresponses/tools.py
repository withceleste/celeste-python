"""OpenResponses protocol tool mappers and shared parsing helpers."""

import warnings
from typing import Any, ClassVar

from celeste.exceptions import UnsupportedParameterWarning
from celeste.tools import (
    Tool,
    ToolCall,
    ToolMapper,
    WebSearch,
    _parse_tool_arguments,
)


class WebSearchMapper(ToolMapper):
    """Map WebSearch to OpenResponses web_search wire format."""

    tool_type = WebSearch
    _supported_fields: ClassVar[set[str]] = {"allowed_domains"}

    def map_tool(self, tool: Tool) -> dict[str, Any]:
        assert isinstance(tool, WebSearch)
        result: dict[str, Any] = {"type": "web_search"}
        if tool.allowed_domains is not None:
            result.setdefault("filters", {})["allowed_domains"] = tool.allowed_domains
        for field in type(tool).model_fields:
            if field == "kind" or field in self._supported_fields:
                continue
            if getattr(tool, field) is not None:
                warnings.warn(
                    f"WebSearch.{field} is not supported by OpenResponses "
                    f"and will be ignored. Workaround: use a raw dict tool instead.",
                    UnsupportedParameterWarning,
                    stacklevel=2,
                )
        return result


TOOL_MAPPERS: list[ToolMapper] = [WebSearchMapper()]


def is_unfinished_call(item: dict[str, Any], response: dict[str, Any]) -> bool:
    """Distinguish truncated calls from programs waiting for a tool result."""
    if item.get("type") != "function_call":
        return False
    status = item.get("status")
    if status != "in_progress":
        return status == "incomplete"
    # A completed program can be waiting on a client-side function.
    caller = item.get("caller")
    if not isinstance(caller, dict) or caller.get("type") != "program":
        return True
    return response.get("status") != "completed"


def parse_tool_calls(response_data: dict[str, Any]) -> list[ToolCall]:
    """Parse executable tool calls, leaving unfinished items in the raw response."""
    tool_calls: list[ToolCall] = []
    for item in response_data.get("output", []):
        if item.get("type") != "function_call" or is_unfinished_call(
            item, response_data
        ):
            continue
        arguments = _parse_tool_arguments(
            item.get("arguments"), name=item.get("name", "")
        )
        tool_calls.append(
            ToolCall(
                id=item.get("call_id", item.get("id", "")),
                name=item.get("name", ""),
                arguments=arguments,
            )
        )
    return tool_calls


def parse_content(output: list[dict[str, Any]]) -> str:
    """Join the text of every output_text part across all message items."""
    return "".join(
        part.get("text") or ""
        for item in output
        if item.get("type") == "message"
        for part in item.get("content", [])
        if part.get("type") == "output_text"
    )


def parse_reasoning(
    output: list[dict[str, Any]],
) -> tuple[str | None, list[dict[str, Any]]]:
    """Extract reasoning from Responses API output items."""
    reasoning_parts: list[str] = []
    signature_blocks: list[dict[str, Any]] = []
    for item in output:
        if item.get("type") == "reasoning":
            signature_blocks.append(item)
            for s in item.get("summary") or []:
                if s.get("type") == "summary_text":
                    text = s.get("text", "")
                    if text:
                        reasoning_parts.append(text)
            for c in item.get("content") or []:
                if c.get("type") == "reasoning_text":
                    text = c.get("text", "")
                    if text:
                        reasoning_parts.append(text)
    text = "\n".join(reasoning_parts) if reasoning_parts else None
    return text, signature_blocks


def native_replay_output(response: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the full output when a stateless turn must resend every item in order."""
    output = response.get("output", [])
    if any(
        item.get("type") not in {"message", "function_call"} or item.get("caller")
        for item in output
    ):
        return [item for item in output if not is_unfinished_call(item, response)]
    return []


def parse_annotations(output: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract URL citation annotations, indexed into the joined parse_content text."""
    annotations: list[dict[str, Any]] = []
    offset = 0
    for item in output:
        if item.get("type") != "message":
            continue
        for part in item.get("content", []):
            if part.get("type") != "output_text":
                continue
            for annotation in part.get("annotations", []):
                if isinstance(annotation, dict):
                    shifted = dict(annotation)
                    for key in ("start_index", "end_index"):
                        if isinstance(shifted.get(key), int):
                            shifted[key] += offset
                    annotations.append(shifted)
            offset += len(part.get("text") or "")
    return annotations


__all__ = [
    "TOOL_MAPPERS",
    "WebSearchMapper",
    "is_unfinished_call",
    "native_replay_output",
    "parse_annotations",
    "parse_content",
    "parse_reasoning",
    "parse_tool_calls",
]
