"""Display-only unwrapping of ``<untrusted_tool_result>`` envelopes on client read paths.

The backend wraps high-risk tool outputs (``web_search``, ``web_extract``, ``browser_*``,
``mcp_*`` and gateway-tagged connector results) inside ``<untrusted_tool_result>`` delimiters
for indirect prompt-injection defense (``agent/tool_dispatch_helpers.py``). Storage and LLM
context keep that wrapper unchanged; viewer-facing read projections strip it so clients such as
Hermes Mobile and JSON renderers receive clean tool payloads.
"""
from __future__ import annotations

import json
import re
from typing import Any

_OPEN_TAG_RE = re.compile(r"^<untrusted_tool_result\b[^>]*>\s*")
_CLOSE_TAG = "</untrusted_tool_result>"
# Matches ``agent/tool_dispatch_helpers.py::_UPSTREAM_ELISION_NOTICE``.
_UPSTREAM_ELISION_NOTICE = (
    "\n[hermes note: this result contains provider-side elision markers "
    '(e.g. "...N more items" / has_more:true). The data shown is INCOMPLETE '
    "— page/fetch the remainder before treating any enumeration as complete.]"
)


def _strip_elision_notice_if_json(payload: str) -> str:
    """Drop the trailing model-facing elision note only when what precedes it is valid JSON."""
    if not payload.endswith(_UPSTREAM_ELISION_NOTICE):
        return payload
    candidate = payload[: -len(_UPSTREAM_ELISION_NOTICE)].strip()
    if not candidate or candidate[0] not in "{[":
        return payload
    try:
        json.loads(candidate)
    except (ValueError, TypeError, RecursionError):
        return payload
    return candidate


def unwrap_untrusted_tool_result(text: str) -> str | None:
    """Return *text* with its outer ``<untrusted_tool_result>`` wrapper removed, or ``None``.

    Any text appended after the closing tag (such as plugin live notes) is preserved.
    """
    stripped = text.lstrip()
    open_match = _OPEN_TAG_RE.match(stripped)
    if open_match is None:
        return None
    close_index = stripped.rfind(_CLOSE_TAG)
    if close_index <= open_match.end():
        return None
    wrapped = stripped[open_match.end() : close_index].strip()
    payload_start = wrapped.find("\n\n")
    payload = (wrapped if payload_start == -1 else wrapped[payload_start + 2 :]).strip()
    payload = _strip_elision_notice_if_json(payload)
    trailing = stripped[close_index + len(_CLOSE_TAG) :]
    return payload + trailing if trailing.strip() else payload


def _unwrap_content(content: Any) -> Any | None:
    """Unwrap a string or multimodal content list; ``None`` when nothing changed."""
    if isinstance(content, str):
        return unwrap_untrusted_tool_result(content)
    if isinstance(content, list):
        changed = False
        out = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text" and isinstance(item.get("text"), str):
                unwrapped = unwrap_untrusted_tool_result(item["text"])
                if unwrapped is not None:
                    out.append({**item, "text": unwrapped})
                    changed = True
                    continue
            out.append(item)
        return out if changed else None
    return None


def untrusted_tool_view(message: Any) -> dict[str, Any] | None:
    """Return a shallow copy of a ``role='tool'`` row with ``<untrusted_tool_result>`` unwrapped.

    Returns ``None`` for non-tool messages or rows without an untrusted wrapper so callers can
    leave the original row untouched.
    """
    if not isinstance(message, dict) or message.get("role") != "tool":
        return None
    unwrapped = _unwrap_content(message.get("content"))
    if unwrapped is None:
        return None
    return {**message, "content": unwrapped}
