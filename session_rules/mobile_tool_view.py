"""Mobile-only Markdown formatting and transport routing for tool inputs and outputs.

Desktop and the browser Webapp render structured tool JSON payloads into custom cards.
Native mobile clients fall back to a generic JSON inspector for nested arrays/objects
(displaying escaped ``\\n`` walls) and choke on trailing ``# Hindsight live session``
blocks appended inside tool outputs.

This module identifies mobile peers (via ``client_identity.kind == "mobile"``,
``session.resume`` ``source`` in ``("ios", "mobile")``, or a native mobile ``User-Agent``)
and formats tool inputs (nested ``args`` fields, keeping ``args`` a valid JSON object) and
tool outputs (bespoke Markdown formatters plus a universal nested-JSON flattener) ONLY for
mobile clients. ``todo.updated``, interactive ``clarify`` requests, Desktop, Webapp, SQLite
storage, and LLM context remain completely untouched.
"""
from __future__ import annotations

import json
from typing import Any

from session_rules.mobile_tool_formatters import (
    MOBILE_TOOL_FORMATTERS,
    format_search_files_plain_text,
    format_session_search_plain_text,
    format_tool_args_for_mobile,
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
    "format_tool_args_for_mobile",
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
    """Fast-path guard before JSON-parsing a WebSocket frame for a mobile peer.

    Matches only ``tool.start`` and ``tool.complete`` events; never touches streaming deltas,
    ``todo.updated`` snapshots, or interactive ``clarify`` / approval server requests.
    """
    return '"tool.complete"' in line or '"tool.start"' in line


def _format_content_for_mobile(tool_name: str | None, content: Any) -> Any | None:
    if isinstance(content, str):
        formatted = format_tool_output_for_mobile(tool_name, content)
        return formatted if isinstance(formatted, str) else None
    if isinstance(content, list):
        changed = False
        out = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text" and isinstance(item.get("text"), str):
                formatted = format_tool_output_for_mobile(tool_name, item["text"])
                if isinstance(formatted, str):
                    out.append({**item, "text": formatted})
                    changed = True
                    continue
            out.append(item)
        return out if changed else None
    return None


def _format_single_tool_call_entry(tc: Any) -> Any | None:
    if not isinstance(tc, dict):
        return None
    fn = tc.get("function")
    if not isinstance(fn, dict):
        return None
    name = fn.get("name")
    raw_args = fn.get("arguments")
    if isinstance(raw_args, str):
        stripped = raw_args.strip()
        if not stripped or stripped[0] != "{":
            return None
        try:
            parsed = json.loads(stripped)
        except (ValueError, TypeError, RecursionError):
            return None
        formatted = format_tool_args_for_mobile(name, parsed)
        if formatted is None:
            return None
        return {**tc, "function": {**fn, "arguments": json.dumps(formatted, ensure_ascii=False)}}
    if isinstance(raw_args, dict):
        formatted = format_tool_args_for_mobile(name, raw_args)
        if formatted is None:
            return None
        return {**tc, "function": {**fn, "arguments": formatted}}
    return None


def _format_assistant_tool_calls(message: dict[str, Any]) -> dict[str, Any] | None:
    raw_calls = message.get("tool_calls")
    is_json_str = isinstance(raw_calls, str)
    if is_json_str:
        try:
            calls = json.loads(raw_calls)
        except (ValueError, TypeError):
            return None
    else:
        calls = raw_calls
    if not isinstance(calls, list) or not calls:
        return None
    changed = False
    out = []
    for tc in calls:
        updated = _format_single_tool_call_entry(tc)
        if updated is not None:
            out.append(updated)
            changed = True
        else:
            out.append(tc)
    if not changed:
        return None
    return {**message, "tool_calls": json.dumps(out, ensure_ascii=False) if is_json_str else out}


def mobile_tool_view(message: Any) -> dict[str, Any] | None:
    """Project one ``role='tool'`` or ``role='assistant'`` row for mobile viewers without mutation."""
    if not isinstance(message, dict):
        return None
    role = message.get("role")
    if role == "assistant" and message.get("tool_calls"):
        return _format_assistant_tool_calls(message)
    if role != "tool":
        return None
    unwrapped = untrusted_tool_view(message)
    row = unwrapped if unwrapped is not None else message
    tool_name = row.get("tool_name") or row.get("name")
    formatted = _format_content_for_mobile(tool_name if isinstance(tool_name, str) else None, row.get("content"))
    if formatted is not None:
        return {**row, "content": formatted}
    return unwrapped


def _rewrite_tool_event(event: Any) -> bool:
    if not isinstance(event, dict):
        return False
    etype = event.get("type")
    if etype not in ("tool.start", "tool.complete"):
        return False
    payload = event.get("payload")
    if not isinstance(payload, dict):
        return False
    name = payload.get("name") or payload.get("tool_name")
    tool_name = name if isinstance(name, str) else None
    changed = False
    if isinstance(payload.get("args"), dict):
        formatted_args = format_tool_args_for_mobile(tool_name, payload["args"])
        if formatted_args is not None:
            payload["args"] = formatted_args
            changed = True
    if etype == "tool.complete" and "result" in payload:
        formatted_res = format_tool_output_for_mobile(tool_name, payload["result"])
        if formatted_res is not None:
            payload["result"] = formatted_res
            changed = True
    return changed


def _rewrite_event_list(events: Any) -> bool:
    if not isinstance(events, list):
        return False
    changed = False
    for event in events:
        if _rewrite_tool_event(event):
            changed = True
    return changed


def rewrite_mobile_ws_frame(line: str) -> str:
    """Rewrite ``tool.start`` and ``tool.complete`` frames for a mobile WebSocket peer."""
    if not should_rewrite_mobile_ws_frame(line):
        return line
    try:
        frame = json.loads(line)
    except (ValueError, TypeError):
        return line
    if not isinstance(frame, dict):
        return line

    if frame.get("method") == "event":
        changed = _rewrite_tool_event(frame.get("params"))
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
