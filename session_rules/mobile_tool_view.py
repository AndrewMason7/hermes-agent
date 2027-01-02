"""Mobile-only Markdown formatting and transport routing for tool outputs.

Desktop and the browser Webapp render structured tool JSON payloads into custom cards.
Native mobile clients fall back to a generic JSON inspector for nested arrays/objects
(displaying escaped ``\\n`` walls) and choke on trailing ``# Hindsight live session``
blocks appended inside tool outputs.

This module identifies mobile peers (via ``client_identity.kind == "mobile"``,
``session.resume`` ``source`` in ``("ios", "mobile")``, or a native mobile ``User-Agent``)
and formats nested tool outputs (``web_search``, ``web_extract``, ``session_search``,
``tool_call``, list-shaped ``search_files``, ``tool_describe``) into clean native Markdown
ONLY for mobile clients. Desktop, Webapp, SQLite storage, and LLM context remain untouched.
"""
from __future__ import annotations

import json
from typing import Any

from session_rules.mobile_tool_formatters import (
    MOBILE_TOOL_FORMATTERS,
    format_search_files_plain_text,
    format_session_search_plain_text,
    format_tool_call_plain_text,
    format_tool_describe_plain_text,
    format_tool_output_for_mobile,
    format_web_extract_plain_text,
    format_web_search_plain_text,
)
from session_rules.untrusted_tool_view import untrusted_tool_view

__all__ = [
    "MOBILE_TOOL_FORMATTERS",
    "format_search_files_plain_text",
    "format_session_search_plain_text",
    "format_tool_call_plain_text",
    "format_tool_describe_plain_text",
    "format_tool_output_for_mobile",
    "format_web_extract_plain_text",
    "format_web_search_plain_text",
    "is_mobile_request",
    "is_mobile_user_agent",
    "is_mobile_ws_headers",
    "mobile_tool_view",
    "rewrite_mobile_ws_frame",
    "should_rewrite_mobile_ws_frame",
]

_BROWSER_UA_TOKENS = ("mozilla/", "electron/", "chrome/", "firefox/", "safari/")
_MOBILE_UA_TOKENS = (
    "cfnetwork/",
    "darwin/",
    "hermes-ios",
    "hermes_ios",
    "hermesios",
    "hermes-mobile",
    "hermes_mobile",
    "hermesmobile",
    "hermes-android",
    "okhttp/",
    "dalvik/",
)
_WS_TOOL_NEEDLES = tuple(f'"{name}"' for name in MOBILE_TOOL_FORMATTERS)


def is_mobile_user_agent(user_agent: str | None) -> bool:
    """Return True only for native mobile app User-Agents (never Electron, Desktop, or browsers)."""
    if not isinstance(user_agent, str) or not user_agent:
        return False
    ua = user_agent.lower()
    if any(token in ua for token in _BROWSER_UA_TOKENS):
        return False
    return any(token in ua for token in _MOBILE_UA_TOKENS)


def is_mobile_request(request: Any) -> bool:
    """Return True when an HTTP request comes from a native mobile client."""
    headers = getattr(request, "headers", None)
    if headers is None:
        return False
    try:
        ua = headers.get("user-agent")
    except (AttributeError, TypeError):
        return False
    return is_mobile_user_agent(ua)


def is_mobile_ws_headers(ws: Any) -> bool:
    """Return True when a WebSocket handshake carries a native mobile User-Agent."""
    return is_mobile_request(ws)


def should_rewrite_mobile_ws_frame(line: str) -> bool:
    """Fast-path guard before JSON-parsing a WebSocket frame for a mobile peer."""
    return '"tool.complete"' in line and any(needle in line for needle in _WS_TOOL_NEEDLES)


def _format_content_for_mobile(tool_name: str, content: Any) -> Any | None:
    if isinstance(content, str):
        return format_tool_output_for_mobile(tool_name, content)
    if isinstance(content, list):
        changed = False
        out = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text" and isinstance(item.get("text"), str):
                formatted = format_tool_output_for_mobile(tool_name, item["text"])
                if formatted is not None:
                    out.append({**item, "text": formatted})
                    changed = True
                    continue
            out.append(item)
        return out if changed else None
    return None


def mobile_tool_view(message: Any) -> dict[str, Any] | None:
    """Project one ``role='tool'`` row for mobile viewers without mutating the source row."""
    if not isinstance(message, dict) or message.get("role") != "tool":
        return None
    unwrapped = untrusted_tool_view(message)
    row = unwrapped if unwrapped is not None else message
    tool_name = row.get("tool_name") or row.get("name")
    if isinstance(tool_name, str) and tool_name in MOBILE_TOOL_FORMATTERS:
        formatted = _format_content_for_mobile(tool_name, row.get("content"))
        if formatted is not None:
            return {**row, "content": formatted}
    return unwrapped


def _rewrite_tool_complete_event(event: Any) -> bool:
    if not isinstance(event, dict) or event.get("type") != "tool.complete":
        return False
    payload = event.get("payload")
    if not isinstance(payload, dict):
        return False
    name = payload.get("name") or payload.get("tool_name")
    if not isinstance(name, str) or name not in MOBILE_TOOL_FORMATTERS or "result" not in payload:
        return False
    formatted = format_tool_output_for_mobile(name, payload["result"])
    if formatted is None:
        return False
    payload["result"] = formatted
    return True


def _rewrite_event_list(events: Any) -> bool:
    if not isinstance(events, list):
        return False
    changed = False
    for event in events:
        if _rewrite_tool_complete_event(event):
            changed = True
    return changed


def rewrite_mobile_ws_frame(line: str) -> str:
    """Rewrite supported ``tool.complete`` frames to Markdown for a mobile WebSocket peer."""
    if not should_rewrite_mobile_ws_frame(line):
        return line
    try:
        frame = json.loads(line)
    except (ValueError, TypeError):
        return line
    if not isinstance(frame, dict):
        return line

    if frame.get("method") == "event":
        changed = _rewrite_tool_complete_event(frame.get("params"))
    else:
        result = frame.get("result")
        if not isinstance(result, dict):
            return line
        changed = _rewrite_event_list(result.get("events"))
        replays = result.get("replays")
        if isinstance(replays, dict):
            for window in replays.values():
                if isinstance(window, dict) and _rewrite_event_list(window.get("events")):
                    changed = True
    return json.dumps(frame, ensure_ascii=False) if changed else line
