"""Universal recursive Markdown flattener and structured Input/Output formatters for mobile.

Keeps top-level scalar fields intact while turning nested ``list`` and ``dict`` values into
readable native Markdown for mobile viewers. Never mutates source dicts/lists.
"""
from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

_EXCESS_BLANK_LINES_RE = re.compile(r"\n{3,}")
_MAX_RENDER_DEPTH = 4
_MAX_LIST_ITEMS = 40
_MAX_SCALAR_CLIP = 1200


def _clean(value: Any, *, single_line: bool = False) -> str:
    if not isinstance(value, str):
        return ""
    text = value.replace("\r\n", "\n").replace("\r", "\n").strip()
    if single_line:
        return " ".join(text.split())
    return _EXCESS_BLANK_LINES_RE.sub("\n\n", text)


def _scalar_str(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    text = _clean(str(value))
    return text[:_MAX_SCALAR_CLIP].rstrip() + "..." if len(text) > _MAX_SCALAR_CLIP else text


def _is_scalar(value: Any) -> bool:
    return value is None or isinstance(value, (str, int, float, bool))


def _render_dict_lines(obj: dict[str, Any], depth: int) -> list[str]:
    items = [(k, v) for k, v in obj.items() if v not in (None, "", [], {})]
    if not items:
        return []
    lines: list[str] = []
    indent = "  " * depth
    for key, val in items:
        if _is_scalar(val):
            s = _scalar_str(val)
            if "\n" in s:
                lines.append(f"{indent}**{key}:**\n{s}")
            else:
                lines.append(f"{indent}**{key}:** {s}")
        else:
            nested = render_value_markdown(val, depth=depth + 1)
            if nested:
                sep = "\n" if ("\n" in nested or nested.startswith("- ")) else " "
                lines.append(f"{indent}**{key}:**{sep}{nested}")
    return lines


def _render_list_items(items: list[Any], depth: int) -> str:
    if not items:
        return "(none)"
    clipped = items[:_MAX_LIST_ITEMS]
    extra = len(items) - len(clipped)
    if all(_is_scalar(item) for item in clipped):
        scalars = [_scalar_str(item) for item in clipped if _scalar_str(item)]
        if not scalars:
            return "(none)"
        if len(scalars) == 1 and depth == 0 and "\n" not in scalars[0]:
            return scalars[0]
        indent = "  " * depth
        out = [f"{indent}- {s}" for s in scalars]
        if extra > 0:
            out.append(f"{indent}- *({extra} more)*")
        return "\n".join(out)

    blocks: list[str] = []
    for idx, item in enumerate(clipped, start=1):
        rendered = render_value_markdown(item, depth=depth + 1) if not _is_scalar(item) else _scalar_str(item)
        if not rendered:
            continue
        if depth == 0 and isinstance(item, dict):
            blocks.append(f"{idx}. {rendered}" if "\n" not in rendered else f"**{idx}.**\n{rendered}")
        else:
            indent = "  " * depth
            blocks.append(f"{indent}- {rendered}")
    if extra > 0:
        blocks.append(f"*({extra} more item(s) omitted)*")
    sep = "\n\n" if depth == 0 and any(isinstance(i, dict) for i in clipped) else "\n"
    return sep.join(blocks)


def render_value_markdown(value: Any, *, depth: int = 0) -> str:
    """Recursively render any nested JSON list/dict into clean Markdown."""
    if _is_scalar(value):
        return _scalar_str(value)
    if depth >= _MAX_RENDER_DEPTH:
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, list):
        return _render_list_items(value, depth)
    if isinstance(value, dict):
        lines = _render_dict_lines(value, depth)
        return "\n".join(lines) if lines else "(empty)"
    return _scalar_str(value)


def flatten_dict_nested_values(
    payload: dict[str, Any],
    *,
    field_formatters: dict[str, Callable[[Any], str | None]] | None = None,
) -> dict[str, Any] | None:
    """Return a copy of *payload* with nested list/dict values flattened to Markdown strings."""
    changed = False
    out: dict[str, Any] = {}
    for key, value in payload.items():
        if isinstance(value, (list, dict)):
            formatted = None
            if field_formatters and key in field_formatters:
                formatted = field_formatters[key](value)
            if formatted is None:
                formatted = render_value_markdown(value)
            out[key] = formatted
            changed = True
        else:
            out[key] = value
    return out if changed else None


# ── Bespoke Checklist / Tool Output Formatters ───────────────────────────────────────────────

def _format_todo_items(todos: Any) -> str | None:
    if not isinstance(todos, list) or not todos:
        return None
    lines: list[str] = []
    for item in todos:
        if not isinstance(item, dict):
            continue
        content = _clean(item.get("content"), single_line=True)
        if not content:
            continue
        tid = _clean(str(item.get("id") or ""), single_line=True)
        status = _clean(item.get("status"), single_line=True).lower()
        indent = "  " if item.get("parent") else ""
        prefix = f"**{tid}.** " if tid else ""
        if status == "completed":
            lines.append(f"{indent}- [x] {prefix}{content}")
        elif status == "in_progress":
            lines.append(f"{indent}- [ ] {prefix}{content} *(in progress)*")
        elif status == "cancelled":
            lines.append(f"{indent}- [ ] ~~{prefix}{content}~~ *(cancelled)*")
        else:
            lines.append(f"{indent}- [ ] {prefix}{content}")
    return "\n".join(lines) if lines else None


def format_todo_list_plain_text(payload: dict[str, Any]) -> str | None:
    checklist = _format_todo_items(payload.get("todos"))
    if checklist is None:
        return None
    summary = payload.get("summary")
    parts: list[str] = []
    if isinstance(summary, dict):
        total = summary.get("total", 0)
        done = summary.get("completed", 0)
        active = summary.get("in_progress", 0)
        pending = summary.get("pending", 0)
        cancelled = summary.get("cancelled", 0)
        counts = [f"{done}/{total} completed"]
        if active:
            counts.append(f"{active} in progress")
        if pending:
            counts.append(f"{pending} pending")
        if cancelled:
            counts.append(f"{cancelled} cancelled")
        parts.append("**" + " | ".join(counts) + "**")
    parts.append(checklist)
    return "\n\n".join(parts)


def format_tool_search_plain_text(payload: dict[str, Any]) -> str | None:
    tools = payload.get("tools")
    if not isinstance(tools, dict) or not tools:
        return None
    queries = payload.get("queries")
    header = ""
    if isinstance(queries, list) and queries:
        q_text = ", ".join(f"`{_clean(str(q), single_line=True)}`" for q in queries if q)
        header = f"**Search:** {q_text} ({len(tools)} match(es))"
    blocks = [header] if header else []
    for name, spec in tools.items():
        if not isinstance(spec, dict):
            continue
        desc = _clean(spec.get("description"))
        source = _clean(spec.get("source_name") or spec.get("source"), single_line=True)
        title = f"### `{name}`" + (f" *({source})*" if source else "")
        blocks.append(f"{title}\n\n{desc}" if desc else title)
    return "\n\n---\n\n".join(blocks) if blocks else None


def format_clarify_plain_text(payload: dict[str, Any]) -> str | None:
    responses = payload.get("responses")
    if not isinstance(responses, list) or not responses:
        return None
    outcome = _clean(payload.get("outcome"), single_line=True)
    blocks = [f"**Outcome:** {outcome}"] if outcome else []
    for idx, entry in enumerate(responses, start=1):
        if not isinstance(entry, dict):
            continue
        question = _clean(entry.get("question"))
        answer = _clean(entry.get("user_response"))
        status = _clean(entry.get("status"), single_line=True)
        parts = [f"**Q{idx}:** {question}"] if question else []
        if answer:
            parts.append(f"**Answer:** {answer}")
        elif status:
            parts.append(f"**Status:** {status}")
        if parts:
            blocks.append("\n\n".join(parts))
    return "\n\n---\n\n".join(blocks) if blocks else None


def format_skills_list_plain_text(payload: dict[str, Any]) -> str | None:
    skills = payload.get("skills")
    if not isinstance(skills, list) or not skills:
        return None
    lines: list[str] = []
    for item in skills:
        if not isinstance(item, dict):
            continue
        name = _clean(item.get("name"), single_line=True)
        if not name:
            continue
        cat = _clean(item.get("category"), single_line=True)
        desc = _clean(item.get("description"), single_line=True)
        tag = f" *({cat})*" if cat else ""
        lines.append(f"- **`{name}`**{tag}: {desc}" if desc else f"- **`{name}`**{tag}")
    return "\n".join(lines) if lines else None


def format_manage_connections_plain_text(payload: dict[str, Any]) -> str | None:
    connectors = payload.get("connectors")
    if not isinstance(connectors, list) or not connectors:
        return None
    lines: list[str] = []
    for item in connectors:
        if not isinstance(item, dict):
            continue
        name = _clean(item.get("connector") or item.get("name"), single_line=True)
        if not name:
            continue
        connected = bool(item.get("connected"))
        status = _clean(item.get("connectionStatus") or item.get("state"), single_line=True)
        icon = "Connected" if connected else (status or "Not connected")
        lines.append(f"- **`{name}`**: {icon}")
    return "\n".join(lines) if lines else None


def format_skill_manage_plain_text(payload: dict[str, Any]) -> str | None:
    results = payload.get("results")
    if not isinstance(results, list) or not results:
        return None
    lines: list[str] = []
    for item in results:
        if not isinstance(item, dict):
            continue
        action = _clean(item.get("action"), single_line=True)
        name = _clean(item.get("name"), single_line=True)
        if not (action or name):
            continue
        fpath = _clean(item.get("file_path"), single_line=True)
        status = "ok" if item.get("success", True) else "failed"
        extra = f" (`{fpath}`)" if fpath else ""
        lines.append(f"- **{action}** `{name}`{extra}: {status}")
    return "\n".join(lines) if lines else None


def format_cronjob_plain_text(payload: dict[str, Any]) -> str | None:
    jobs = payload.get("jobs")
    if isinstance(jobs, list) and jobs:
        return render_value_markdown(jobs)
    job = payload.get("job")
    if isinstance(job, dict) and job:
        return render_value_markdown(job)
    return None


# ── Bespoke Tool Input (`args`) Field Formatters ─────────────────────────────────────────────

def _format_delegate_tasks(tasks: Any) -> str | None:
    if not isinstance(tasks, list) or not tasks:
        return None
    blocks: list[str] = []
    for idx, task in enumerate(tasks, start=1):
        if not isinstance(task, dict):
            continue
        goal = _clean(task.get("goal"))
        ctx = _clean(task.get("context"))
        parts = [f"**{idx}. Goal:** {goal}"] if goal else []
        if ctx:
            parts.append(f"**Context:** {ctx}")
        if parts:
            blocks.append("\n\n".join(parts))
    return "\n\n---\n\n".join(blocks) if blocks else None


def _format_clarify_questions(questions: Any) -> str | None:
    if not isinstance(questions, list) or not questions:
        return None
    blocks: list[str] = []
    for idx, q in enumerate(questions, start=1):
        if not isinstance(q, dict):
            continue
        text = _clean(q.get("question"))
        choices = q.get("choices")
        parts = [f"**{idx}.** {text}"] if text else []
        if isinstance(choices, list) and choices:
            parts.append("\n".join(f"- {_clean(str(c), single_line=True)}" for c in choices if c))
        if parts:
            blocks.append("\n\n".join(parts))
    return "\n\n---\n\n".join(blocks) if blocks else None


def _format_operations_list(ops: Any) -> str | None:
    if not isinstance(ops, list) or not ops:
        return None
    blocks: list[str] = []
    for idx, op in enumerate(ops, start=1):
        if not isinstance(op, dict):
            continue
        action = _clean(op.get("action"), single_line=True)
        name = _clean(op.get("name"), single_line=True)
        header = f"**{idx}. {action}**" + (f" `{name}`" if name else "")
        rest = {k: v for k, v in op.items() if k not in ("action", "name") and v not in (None, "")}
        body = render_value_markdown(rest, depth=1) if rest else ""
        blocks.append(f"{header}\n{body}" if body else header)
    return "\n\n".join(blocks) if blocks else None


def _format_tool_calls_arg(calls: Any) -> str | None:
    if not isinstance(calls, list) or not calls:
        return None
    blocks: list[str] = []
    for idx, call in enumerate(calls, start=1):
        if not isinstance(call, dict):
            continue
        name = _clean(call.get("name"), single_line=True) or f"call-{idx}"
        args = call.get("arguments")
        body = render_value_markdown(args, depth=1) if isinstance(args, dict) and args else ""
        blocks.append(f"**{idx}. `{name}`**\n{body}" if body else f"**{idx}. `{name}`**")
    return "\n\n".join(blocks) if blocks else None


_INPUT_FIELD_FORMATTERS: dict[str, dict[str, Callable[[Any], str | None]]] = {
    "todo_list": {"todos": _format_todo_items},
    "todo": {"todos": _format_todo_items},
    "delegate_task": {"tasks": _format_delegate_tasks},
    "clarify": {"questions": _format_clarify_questions},
    "memory": {"operations": _format_operations_list},
    "skill_manage": {"operations": _format_operations_list},
    "tool_call": {"calls": _format_tool_calls_arg},
}


def format_tool_args_for_mobile(tool_name: str | None, args: Any) -> dict[str, Any] | None:
    """Flatten nested list/dict values inside tool *args* while preserving top-level dict shape."""
    if not isinstance(args, dict) or not args:
        return None
    field_map = _INPUT_FIELD_FORMATTERS.get(tool_name or "")
    return flatten_dict_nested_values(args, field_formatters=field_map)
