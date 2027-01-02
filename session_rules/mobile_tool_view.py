"""Mobile-only plain-text formatting for ``web_search`` tool outputs.

Desktop and the browser Webapp render ``web_search`` JSON payloads into custom search-result
cards (``extractSearchResults``). Native mobile clients currently fall back to a generic
JSON inspector for ``web_search`` objects, displaying nested keys and escaped newlines raw.

This module formats ``web_search`` results into clean, human-readable text ONLY for mobile
clients (identified by ``client_identity.kind == "mobile"``, ``source`` in ``("ios", "mobile")``,
or a native mobile ``User-Agent``). Desktop, Webapp, SQLite storage, and LLM context remain
completely untouched.
"""
from __future__ import annotations

import json
import re
from typing import Any

from session_rules.untrusted_tool_view import untrusted_tool_view, unwrap_untrusted_tool_result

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
_EXCESS_BLANK_LINES_RE = re.compile(r"\n{3,}")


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


def _clean_text(value: Any, *, single_line: bool = False) -> str:
    if not isinstance(value, str):
        return ""
    text = value.replace("\r\n", "\n").replace("\r", "\n").strip()
    if single_line:
        return " ".join(text.split())
    return _EXCESS_BLANK_LINES_RE.sub("\n\n", text)


def _extract_search_items(payload: dict[str, Any]) -> list[dict[str, Any]]:
    data = payload.get("data")
    candidates: list[Any] = []
    if isinstance(data, dict):
        candidates.extend((data.get("web"), data.get("results")))
    web = payload.get("web")
    if isinstance(web, dict):
        candidates.append(web.get("results"))
    else:
        candidates.append(web)
    candidates.append(payload.get("results"))
    for candidate in candidates:
        if isinstance(candidate, list):
            items = [item for item in candidate if isinstance(item, dict)]
            if items:
                return items
    return []


def format_web_search_plain_text(raw: Any) -> str | None:
    """Format a ``web_search`` JSON object/string into clean plain text, or ``None`` if unchanged."""
    payload: Any = raw
    if isinstance(raw, str):
        unwrapped = unwrap_untrusted_tool_result(raw)
        candidate = (unwrapped if unwrapped is not None else raw).strip()
        if not candidate or candidate[0] != "{":
            return None
        try:
            payload = json.loads(candidate)
        except (ValueError, TypeError, RecursionError):
            return None
    if not isinstance(payload, dict):
        return None
    if payload.get("success") is False or payload.get("ok") is False:
        return None

    answer = _clean_text(payload.get("answer") or payload.get("summary"))
    items = _extract_search_items(payload)
    if not items and not answer:
        return None

    blocks: list[str] = []
    if answer:
        blocks.append(answer)
    for idx, item in enumerate(items, start=1):
        title = _clean_text(item.get("title") or item.get("name"), single_line=True)
        url = _clean_text(item.get("url") or item.get("href") or item.get("link"), single_line=True)
        desc = _clean_text(
            item.get("description") or item.get("snippet") or item.get("content") or item.get("body")
        )
        if not (title or url or desc):
            continue
        header_lines = []
        if title:
            header_lines.append(f"{idx}. {title}")
        elif url:
            header_lines.append(f"{idx}. {url}")
            url = ""
        if url:
            header_lines.append(url)
        block = "\n".join(header_lines)
        if desc:
            block = f"{block}\n\n{desc}" if block else desc
        blocks.append(block)
    return "\n\n---\n\n".join(blocks) if blocks else None


def _format_content_for_mobile(content: Any) -> Any | None:
    if isinstance(content, str):
        return format_web_search_plain_text(content)
    if isinstance(content, list):
        changed = False
        out = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text" and isinstance(item.get("text"), str):
                formatted = format_web_search_plain_text(item["text"])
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
    if tool_name == "web_search":
        formatted = _format_content_for_mobile(row.get("content"))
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
    if name != "web_search" or "result" not in payload:
        return False
    formatted = format_web_search_plain_text(payload["result"])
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
    """Rewrite ``web_search`` ``tool.complete`` frames to plain text for a mobile WebSocket peer."""
    if '"web_search"' not in line or '"tool.complete"' not in line:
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
