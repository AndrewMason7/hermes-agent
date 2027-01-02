"""Tool-specific Markdown formatters for native mobile client display.

Each formatter parses a structured tool output (dict or JSON string, tolerating an outer
``<untrusted_tool_result>`` wrapper and any trailing ``# Hindsight live session`` block) and
returns clean Markdown text for mobile viewers, or ``None`` when the input does not match an
expected structured shape (leaving errors and already-plain text untouched).
"""
from __future__ import annotations

import json
import re
from typing import Any

from session_rules.mobile_tool_generic import (
    flatten_dict_nested_values,
    format_clarify_plain_text,
    format_cronjob_plain_text,
    format_manage_connections_plain_text,
    format_skill_manage_plain_text,
    format_skills_list_plain_text,
    format_todo_list_plain_text,
    format_tool_args_for_mobile,
    format_tool_search_plain_text,
    render_value_markdown,
)
from session_rules.untrusted_tool_view import unwrap_untrusted_tool_result

_EXCESS_BLANK_LINES_RE = re.compile(r"\n{3,}")
_HINDSIGHT_MARKER_RE = re.compile(r"\n+# Hindsight live session\b")
_MAX_SESSION_EXCERPT_CHARS = 700
_MAX_SESSION_MESSAGES = 8


def clean_text(value: Any, *, single_line: bool = False) -> str:
    if not isinstance(value, str):
        return ""
    text = value.replace("\r\n", "\n").replace("\r", "\n").strip()
    if single_line:
        return " ".join(text.split())
    return _EXCESS_BLANK_LINES_RE.sub("\n\n", text)


def _strip_hindsight_trailer(text: str) -> str:
    match = _HINDSIGHT_MARKER_RE.search(text)
    if match is None:
        return text
    return text[: match.start()].rstrip()


def parse_tool_json_object(raw: Any) -> dict[str, Any] | None:
    """Parse *raw* (dict or string) into a JSON object, stripping wrappers and Hindsight trailers."""
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str):
        return None
    unwrapped = unwrap_untrusted_tool_result(raw)
    candidate = (unwrapped if unwrapped is not None else raw).strip()
    if not candidate or candidate[0] != "{":
        return None
    for text in (candidate, _strip_hindsight_trailer(candidate)):
        if not text:
            continue
        try:
            parsed = json.loads(text)
        except (ValueError, TypeError, RecursionError):
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def _extract_search_items(payload: dict[str, Any]) -> list[dict[str, Any]]:
    data = payload.get("data")
    candidates: list[Any] = []
    if isinstance(data, dict):
        candidates.extend((data.get("web"), data.get("results")))
    web = payload.get("web")
    candidates.append(web.get("results") if isinstance(web, dict) else web)
    candidates.append(payload.get("results"))
    for candidate in candidates:
        if isinstance(candidate, list):
            items = [item for item in candidate if isinstance(item, dict)]
            if items:
                return items
    return []


def format_web_search_plain_text(raw: Any) -> str | None:
    """Format a ``web_search`` JSON payload into numbered Markdown results."""
    payload = parse_tool_json_object(raw)
    if payload is None or payload.get("success") is False or payload.get("ok") is False:
        return None
    answer = clean_text(payload.get("answer") or payload.get("summary"))
    items = _extract_search_items(payload)
    if not items and not answer:
        return None

    blocks: list[str] = [answer] if answer else []
    for idx, item in enumerate(items, start=1):
        title = clean_text(item.get("title") or item.get("name"), single_line=True)
        url = clean_text(item.get("url") or item.get("href") or item.get("link"), single_line=True)
        desc = clean_text(
            item.get("description") or item.get("snippet") or item.get("content") or item.get("body")
        )
        if not (title or url or desc):
            continue
        header = [f"{idx}. {title}"] if title else ([f"{idx}. {url}"] if url else [])
        if title and url:
            header.append(url)
        block = "\n".join(header)
        if desc:
            block = f"{block}\n\n{desc}" if block else desc
        blocks.append(block)
    return "\n\n---\n\n".join(blocks) if blocks else None


def format_web_extract_plain_text(raw: Any) -> str | None:
    """Format a ``web_extract`` JSON payload into native Markdown article(s)."""
    payload = parse_tool_json_object(raw)
    if payload is None:
        return None
    results = payload.get("results")
    if not isinstance(results, list) or not results:
        return None
    pages = [item for item in results if isinstance(item, dict)]
    if not pages:
        return None

    multi = len(pages) > 1
    blocks: list[str] = []
    for idx, page in enumerate(pages, start=1):
        title = clean_text(page.get("title"), single_line=True)
        url = clean_text(page.get("url"), single_line=True)
        content = clean_text(page.get("content"))
        error = clean_text(page.get("error"))
        if not (title or url or content or error):
            continue
        prefix = f"{idx}. " if multi else ""
        heading = f"## {prefix}{title}" if title else (f"## {prefix}{url}" if url else "")
        parts = [p for p in (heading, url if title and url else "") if p]
        if error and not content:
            parts.append(f"**Error:** {error}")
        elif content:
            parts.append(content)
            if error:
                parts.append(f"**Error:** {error}")
        blocks.append("\n\n".join(parts))
    return "\n\n---\n\n".join(blocks) if blocks else None


def _clip_excerpt(text: str, limit: int = _MAX_SESSION_EXCERPT_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "..."


def _format_session_messages(messages: Any) -> list[str]:
    if not isinstance(messages, list):
        return []
    lines: list[str] = []
    for msg in messages[:_MAX_SESSION_MESSAGES]:
        if not isinstance(msg, dict):
            continue
        role = clean_text(msg.get("role"), single_line=True) or "message"
        body = _clip_excerpt(clean_text(msg.get("content")))
        if not body:
            continue
        msg_id = msg.get("id")
        label = f"**{role}** (#{msg_id})" if msg_id is not None else f"**{role}**"
        lines.append(f"{label}:\n{body}")
    extra = len(messages) - _MAX_SESSION_MESSAGES
    if extra > 0:
        lines.append(f"*({extra} more message(s) omitted)*")
    return lines


def _format_session_entry(idx: int, item: dict[str, Any]) -> str | None:
    title = clean_text(item.get("title") or item.get("session_id"), single_line=True)
    meta = [
        clean_text(item.get(key), single_line=True)
        for key in ("when", "source", "model")
        if item.get(key)
    ]
    snippet = clean_text(item.get("snippet"))
    msg_blocks = _format_session_messages(item.get("messages"))
    if not (title or snippet or msg_blocks):
        return None
    parts = [f"### {idx}. {title}"] if title else []
    if meta:
        parts.append(" | ".join(meta))
    if snippet:
        parts.append(f"> {_clip_excerpt(snippet, 400)}")
    if msg_blocks:
        parts.extend(msg_blocks)
    return "\n\n".join(parts)


def format_session_search_plain_text(raw: Any) -> str | None:
    """Format ``session_search`` discovery or scroll JSON into readable Markdown."""
    payload = parse_tool_json_object(raw)
    if payload is None or payload.get("success") is False:
        return None

    results = payload.get("results")
    if isinstance(results, list) and results:
        entries = [item for item in results if isinstance(item, dict)]
        if not entries or not any("session_id" in e or "snippet" in e or "messages" in e for e in entries):
            return None
        query = clean_text(payload.get("query"), single_line=True)
        header = f"**Query:** `{query}` ({len(entries)} result(s))" if query else ""
        blocks = [header] if header else []
        for idx, entry in enumerate(entries, start=1):
            formatted = _format_session_entry(idx, entry)
            if formatted:
                blocks.append(formatted)
        return "\n\n---\n\n".join(blocks) if blocks else None

    messages = payload.get("messages")
    if isinstance(messages, list) and messages:
        title = clean_text(payload.get("title") or payload.get("session_id"), single_line=True)
        msg_blocks = _format_session_messages(messages)
        if not msg_blocks:
            return None
        header = f"### {title}" if title else ""
        return "\n\n".join([header, *msg_blocks]) if header else "\n\n".join(msg_blocks)
    return None


def format_search_files_plain_text(raw: Any) -> str | None:
    """Format ``search_files`` list-shaped responses (``matches`` or ``files``) into Markdown."""
    payload = parse_tool_json_object(raw)
    if payload is None or payload.get("error"):
        return None
    if isinstance(payload.get("matches_text"), str):
        return None

    matches = payload.get("matches")
    if isinstance(matches, list) and matches:
        grouped: dict[str, list[str]] = {}
        for item in matches:
            if not isinstance(item, dict):
                continue
            path = clean_text(item.get("path"), single_line=True) or "(unknown)"
            line_no = item.get("line")
            content = clean_text(item.get("content"), single_line=True)
            prefix = f"`{line_no}`: " if line_no is not None else ""
            grouped.setdefault(path, []).append(f"- {prefix}`{content}`" if content else f"- {prefix}(empty)")
        if not grouped:
            return None
        sections = [f"**`{path}`**\n" + "\n".join(rows) for path, rows in grouped.items()]
        summary = clean_text(payload.get("complete"), single_line=True)
        if summary:
            sections.append(f"*{summary}*")
        return "\n\n".join(sections)

    files = payload.get("files")
    if isinstance(files, list) and files:
        file_lines = [f"- `{clean_text(path, single_line=True)}`" for path in files if isinstance(path, str) and path]
        if not file_lines:
            return None
        total = payload.get("total_count", len(file_lines))
        return f"**{total} file(s):**\n" + "\n".join(file_lines)
    return None


def format_tool_describe_plain_text(raw: Any) -> str | None:
    """Format ``tool_describe`` schema JSON into concise Markdown docs."""
    payload = parse_tool_json_object(raw)
    if payload is None:
        return None
    tools = payload.get("tools")
    if not isinstance(tools, dict) or not tools:
        return None

    blocks: list[str] = []
    for name, spec in tools.items():
        if not isinstance(spec, dict):
            continue
        desc = clean_text(spec.get("description"))
        params = spec.get("parameters")
        props = params.get("properties") if isinstance(params, dict) else None
        required = set(params.get("required") or []) if isinstance(params, dict) else set()
        parts = [f"### `{name}`"]
        if desc:
            parts.append(desc)
        if isinstance(props, dict) and props:
            param_lines = ["**Parameters:**"]
            for pname, pspec in props.items():
                if not isinstance(pspec, dict):
                    continue
                ptype = clean_text(pspec.get("type"), single_line=True) or "any"
                req_tag = ", required" if pname in required else ""
                pdesc = clean_text(pspec.get("description"), single_line=True)
                line = f"- `{pname}` (`{ptype}{req_tag}`)"
                if pdesc:
                    line += f": {pdesc}"
                param_lines.append(line)
            parts.append("\n".join(param_lines))
        blocks.append("\n\n".join(parts))
    return "\n\n---\n\n".join(blocks) if blocks else None


def _format_single_tool_call_response(name: str, response: Any) -> str:
    formatter = MOBILE_TOOL_FORMATTERS.get(name)
    if formatter is not None:
        formatted = formatter(response)
        if formatted is not None:
            return formatted
    parsed = parse_tool_json_object(response)
    if parsed is not None:
        if isinstance(parsed.get("result"), str):
            return clean_text(parsed["result"])
        return json.dumps(parsed, indent=2, ensure_ascii=False)
    return clean_text(response) if isinstance(response, str) else str(response)


def format_tool_call_plain_text(raw: Any) -> str | None:
    """Format ``tool_call`` single-call unwrapped payloads and multi-call batch envelopes."""
    payload = parse_tool_json_object(raw)
    if payload is None:
        return None

    results = payload.get("results")
    if isinstance(results, list) and results:
        entries = [item for item in results if isinstance(item, dict) and "name" in item and "response" in item]
        if entries:
            blocks: list[str] = []
            for idx, entry in enumerate(entries, start=1):
                name = clean_text(entry.get("name"), single_line=True) or f"call-{idx}"
                body = _format_single_tool_call_response(name, entry.get("response"))
                blocks.append(f"### {idx}. `{name}`\n\n{body}" if body else f"### {idx}. `{name}`")
            return "\n\n---\n\n".join(blocks) if blocks else None

    for candidate_fn in (
        format_session_search_plain_text,
        format_web_search_plain_text,
        format_web_extract_plain_text,
    ):
        formatted = candidate_fn(payload)
        if formatted is not None:
            return formatted
    return None


def _dict_formatter(fn):
    def _wrapped(raw: Any) -> str | None:
        payload = parse_tool_json_object(raw)
        return fn(payload) if payload is not None else None
    return _wrapped


def _parse_json_list(raw: Any) -> list[Any] | None:
    if isinstance(raw, list):
        return raw
    if not isinstance(raw, str):
        return None
    unwrapped = unwrap_untrusted_tool_result(raw)
    candidate = (unwrapped if unwrapped is not None else raw).strip()
    if not candidate or candidate[0] != "[":
        return None
    try:
        parsed = json.loads(candidate)
    except (ValueError, TypeError, RecursionError):
        return None
    return parsed if isinstance(parsed, list) else None


MOBILE_TOOL_FORMATTERS = {
    "web_search": format_web_search_plain_text,
    "web_extract": format_web_extract_plain_text,
    "session_search": format_session_search_plain_text,
    "search_files": format_search_files_plain_text,
    "tool_describe": format_tool_describe_plain_text,
    "tool_call": format_tool_call_plain_text,
    "todo_list": _dict_formatter(format_todo_list_plain_text),
    "todo": _dict_formatter(format_todo_list_plain_text),
    "tool_search": _dict_formatter(format_tool_search_plain_text),
    "clarify": _dict_formatter(format_clarify_plain_text),
    "skills_list": _dict_formatter(format_skills_list_plain_text),
    "manage_connections": _dict_formatter(format_manage_connections_plain_text),
    "skill_manage": _dict_formatter(format_skill_manage_plain_text),
    "cronjob_manage": _dict_formatter(format_cronjob_plain_text),
    "cronjob": _dict_formatter(format_cronjob_plain_text),
}


def format_tool_output_for_mobile(tool_name: str | None, raw: Any) -> Any | None:
    """Format *raw* tool output for mobile viewers (bespoke Markdown or universal nested flattener)."""
    if isinstance(tool_name, str):
        formatter = MOBILE_TOOL_FORMATTERS.get(tool_name)
        if formatter is not None:
            formatted = formatter(raw)
            if formatted is not None:
                return formatted

    payload = parse_tool_json_object(raw)
    if payload is not None:
        flattened = flatten_dict_nested_values(payload)
        if flattened is None:
            return None
        return flattened if isinstance(raw, dict) else json.dumps(flattened, ensure_ascii=False)

    root_list = _parse_json_list(raw)
    if root_list is not None:
        return render_value_markdown(root_list)
    return None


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
]
