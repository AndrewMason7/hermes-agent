"""Host-side RPC servers for execute_code sandboxes.

Two transports share one request pipeline (token check → allow-list → call
budget → dispatch under output silence → log): ``_rpc_server_loop`` serves the
local UDS/TCP socket, ``_rpc_poll_loop`` polls a remote filesystem for request
files via ``env.execute()``.
"""

import base64
import binascii
import functools
import json
import logging
import re
import secrets
import shlex
import socket
import threading
import time

from agent.redaction.cut import CONTEXT_CHARS, hidden_head, hidden_strings
from agent.session_worktrees import note_nested_tool_call
from agent.thread_scoped_output import thread_scoped_silence
from tools import terminal_tool as _terminal_tool
from tools.builtin.files.tracking import programmatic_file_read
from tools.context import CallIds, outside_script_stop
from tools.registry import tool_error
from tools.terminal_tool_guards import trailing_amp_background_command
from tools.user_device.dispatch import routes_device

# Logger name kept as the origin module's so existing log expectations hold.
logger = logging.getLogger("tools.code_execution_tool")

# One request line on the socket transport. The token sits inside the line, so the line is buffered
# before its sender is known: it may not grow without limit. Far above any real call; a write_file
# body is the large case.
MAX_RPC_REQUEST_BYTES = 64 * 1024 * 1024

# Matches generated file-RPC names carrying a pid (and optional per-module nonce) prefix so
# responses correlate to the exact caller process without collisions across forks/subprocesses.
_REQ_TAG_RE = re.compile(r"^req_(\d+(?:_[0-9a-f]+)*)_(\d{6})$")

# How much of a failed call's error the execute_code result shows.
_ERROR_CHARS = 300

# Terminal parameters that must not be used from ephemeral sandbox scripts.
_TERMINAL_BLOCKED_PARAMS = {"background", "pty", "notify", "notify_on_complete", "watch_patterns", "heartbeat", "persist_on_release"}


def dispatch_sandbox_call(tool_name: str, tool_args: dict, task_id: str, **identity) -> str:
    """Run one tool call a sandbox script made, then record it like the same call made directly."""
    # health: allow PLC0415 -- tools.calls triggers discovery of code_execution_tool, which imports this module.
    from tools import calls as tool_calls

    # ``device`` sends a call to another machine (the user's computer, a saved SSH machine). The
    # model picks that in a tool call of its own; a script's calls stay on the agent's own backend,
    # where the script runs next to whatever else can read its RPC token, and the stubs never send
    # it. Refused, not dropped: dropping would run the call on a machine its sender did not name.
    # A plugin tool's own ``device`` parameter is not a routing target and passes, as in dispatch.
    # Decided here, not in the RPC loop: the session kernel's serving thread carries no context,
    # and which tool a name resolves to depends on the cell's profile.
    if (isinstance(tool_args, dict) and tool_args.get("device") not in (None, "", "agent")
            and routes_device(tool_name)):
        result = tool_error("'device' is not available to tool calls made from execute_code: terminal and file "
                            "calls there always use the agent's own terminal backend. Call the tool directly to "
                            "use another device.")
        # Plugins that watch tool calls saw this attempt while it was still dispatched; they still do.
        tool_calls.notify_refused_call(tool_name, tool_args, result, CallIds(task_id=task_id, **identity))
        return result
    with programmatic_file_read():
        result = tool_calls.handle_function_call(tool_name, tool_args, task_id=task_id, **identity)
    note_nested_tool_call(tool_name, tool_args, task_id, result)
    return result


def _default_dispatch(task_id, session_id=None, turn_id=None, conversation_id=None):
    def dispatch(tool_name, tool_args):
        return dispatch_sandbox_call(tool_name, tool_args, task_id, session_id=session_id,
                                     turn_id=turn_id, conversation_id=conversation_id)
    return dispatch


def _private_dirs_cmd(root: str, *subdirs: str) -> str:
    """Shell command creating *root* (and optional *subdirs* under it) owner-only
    on a shared host. ``umask 077`` makes intermediates and leaves private at
    creation (no mkdir-then-chmod window where a co-tenant could open a dir fd);
    ``chmod`` then repairs any named dir that already existed with permissive
    modes."""
    mkdir = " ".join(shlex.quote(d) for d in (subdirs or (root,)))
    chmod = " ".join(shlex.quote(d) for d in (root, *subdirs))
    return f"umask 077 && mkdir -p {mkdir} && chmod 700 {chmod}"


def _execute_checked(env, cmd: str, what: str, *, timeout: int, **kwargs) -> dict:
    """Run *cmd* from ``/`` and raise ``RuntimeError`` on a non-zero exit.

    Used where a silent failure would ship secrets or code into a missing,
    half-written, or still-permissive remote path. The error carries the
    command output only, never the payload."""
    result = env.execute(cmd, cwd="/", timeout=timeout, **kwargs)
    if result.get("returncode", 1) != 0:
        raise RuntimeError(f"{what} failed: {result.get('output')!r}")
    return result


def _remote_write(env, remote_path: str, content: str, *, atomic: bool = False,
                  timeout: int = 30, check: bool = False):
    """Write *content* owner-only to *remote_path*; returns the execute() result
    (``check=True`` raises on failure via _execute_checked).

    The base64 payload always travels as ``stdin_data``: pipe-mode backends
    (ssh, docker, local: the real shared-host ones) deliver it on
    real stdin, so it never enters argv where a co-tenant can read it via
    ``/proc/*/cmdline``; ``BaseEnvironment.execute`` embeds it as a heredoc
    for heredoc-mode backends (modal, daytona, vercel), and managed_modal
    forwards it as ``stdinData``, the same contract ``_write_to_sandbox``
    relies on."""
    encoded = base64.b64encode(content.encode("utf-8", errors="replace")).decode("ascii")
    target = shlex.quote(remote_path)
    write = (f"base64 -d > {target}.tmp && mv -f {target}.tmp {target}"
             if atomic else f"base64 -d > {target}")
    cmd = f"umask 077 && {write}"
    if check:
        return _execute_checked(env, cmd, f"remote file ship for {remote_path!r}",
                                timeout=timeout, stdin_data=encoded)
    return env.execute(cmd, cwd="/", timeout=timeout, stdin_data=encoded)


def _rpc_token_ok(request: object, rpc_token: str) -> bool:
    """Constant-time token check; an empty server token fails closed. Compared as bytes:
    compare_digest raises TypeError on a non-ASCII str, and the token is script-supplied JSON.
    Never raises: the request is whatever JSON the sender wrote, so one that is not an object, or
    whose token is not text, is refused without being printed (``str()`` of deep nesting raises),
    and a token no UTF-8 text encodes (a lone surrogate) is compared in escaped form."""
    token = request.get("token") if isinstance(request, dict) else None
    return bool(rpc_token) and isinstance(token, str) and secrets.compare_digest(
        token.encode("utf-8", "backslashreplace"), rpc_token.encode()
    )


class RpcLog(list):
    """Dispatch receipts only. Keep the first over-budget refusal separately per cell."""

    limit_error: dict[str, str] | None = None
    in_flight: str | None = None  # dispatched, not yet answered: its effects may already exist


def _handle_rpc_request(request: dict, *, allowed_tools: frozenset, tool_call_counter: list,
                        max_tool_calls: int, dispatch, tool_call_log: list, call_start: float,
                        where: str) -> str:
    """Enforce allow-list + budget, then dispatch one authenticated request. Only a dispatched
    call consumes budget and is logged; refusals made here are free, one made by the dispatch
    counts as a failed call."""
    if not isinstance(request, dict):
        return tool_error("Malformed RPC request: expected a JSON object.")
    tool_name = request.get("tool", "")
    tool_args = request.get("args", {})
    if not isinstance(tool_name, str) or tool_name not in allowed_tools:
        return tool_error(f"Tool '{tool_name}' is not available in execute_code. "
                          f"Available: {', '.join(sorted(allowed_tools))}")
    if not isinstance(tool_args, dict):
        return tool_error(
            f"Malformed RPC request: 'args' must be a JSON object (got {type(tool_args).__name__})."
        )
    if tool_call_counter[0] >= max_tool_calls:
        message = (f"Tool call limit reached ({max_tool_calls}). "
                   "No more tool calls allowed in this execution.")
        if isinstance(tool_call_log, RpcLog) and tool_call_log.limit_error is None:
            tool_call_log.limit_error = {"tool": tool_name, "error": message}
        return tool_error(message)
    if tool_name == "terminal":
        tool_args = dict(tool_args)
        for param in _TERMINAL_BLOCKED_PARAMS:
            tool_args.pop(param, None)
        cmd = tool_args.get("command")
        if isinstance(cmd, str) and trailing_amp_background_command(cmd) is not None:
            return tool_error(
                "Background execution (trailing '&') is not allowed from execute_code. "
                "Run foreground commands inside execute_code, or use the top-level terminal() tool."
            )
        timeout_val = tool_args.get("timeout")
        if isinstance(timeout_val, str):
            try:
                parsed_timeout = float(timeout_val)
            except ValueError:
                parsed_timeout = None
            if parsed_timeout is not None and parsed_timeout > _terminal_tool.FOREGROUND_MAX_TIMEOUT:
                tool_args["timeout"] = _terminal_tool.FOREGROUND_MAX_TIMEOUT
        elif isinstance(timeout_val, (int, float)) and not isinstance(timeout_val, bool):
            if timeout_val > _terminal_tool.FOREGROUND_MAX_TIMEOUT:
                tool_args["timeout"] = _terminal_tool.FOREGROUND_MAX_TIMEOUT
    # Silence handler status prints so they don't leak into the CLI spinner.
    if isinstance(tool_call_log, RpcLog):
        tool_call_log.in_flight = tool_name
    try:
        with thread_scoped_silence():
            result = dispatch(tool_name, tool_args)
    except Exception as exc:
        logger.error("Tool call failed in %s: %s", where, exc, exc_info=True)
        result = tool_error(str(exc))
    tool_call_counter[0] += 1
    entry = {"tool": tool_name, "duration": round(time.monotonic() - call_start, 2)}
    error = _result_error(result)
    if error:
        entry["error"] = error
    tool_call_log.append(entry)
    if isinstance(tool_call_log, RpcLog):
        tool_call_log.in_flight = None  # after counting: a racing reader may see both, never neither
    return result


def _result_error(result):
    """The ``error`` of a JSON-object tool result, else ``""``. Not hidden yet, see ``_shown_error``."""
    if not isinstance(result, str) or not result.startswith("{") or '"error"' not in result:
        return ""
    try:
        body = json.loads(result)
    except ValueError:
        return ""
    error = body.get("error") if isinstance(body, dict) else None
    # A text keeps what ``hidden_head`` reads past the limit, no more: the log lives as long as its kernel.
    return error[:_ERROR_CHARS + CONTEXT_CHARS] if isinstance(error, str) else error or ""


def _shown_error(error) -> str:
    """*error* hidden like the script's own output: ``tool_errors`` stands beside it in the same result."""
    from agent.redact import redact_code_output  # health: allow PLC0415 -- not loaded with this module
    text = str(hidden_strings(error, _ERROR_CHARS, redact_code_output) if isinstance(error, (dict, list)) else error)
    # Never empty: the call did fail, also when its error is one long secret.
    return hidden_head(text, _ERROR_CHARS, redact_code_output) or "(error text hidden: it is a secret)"


def tool_errors_since(tool_call_log: list, start: int = 0) -> list:
    """Failed in-script tool calls since *start*, for the execute_code result: a script that
    ignores a helper's ``{"error": ...}`` return would otherwise report plain success while
    the write/patch it relied on never happened.

    Secrets are hidden here and not when a call is logged: this runs in the cell's own context, while a
    session kernel's serving thread has none and would follow the launch profile's settings."""
    limit_error = tool_call_log.limit_error if isinstance(tool_call_log, RpcLog) else None
    failed = [e for e in tool_call_log[start:] if e.get("error")][:4 if limit_error else 5]
    errors = [{"tool": e["tool"], "error": _shown_error(e["error"])} for e in failed]
    return errors + [limit_error] if limit_error else errors


def in_flight_fields(tool_call_log: list) -> dict[str, str]:
    """Name the call a killed cell left unanswered; ``tool_calls_made`` counts answered calls only."""
    tool = getattr(tool_call_log, "in_flight", None)
    if not tool:
        return {}
    return {"tool_in_flight": tool, "tool_in_flight_note": (
        f"A {tool} call had not returned when this cell ended. It may have taken effect and may still be "
        "running; check its effects before repeating it.")}


def _rpc_server_loop(server_sock: socket.socket, task_id: str, tool_call_log: list,
                     tool_call_counter: list, max_tool_calls: int, allowed_tools: frozenset,
                     stop_event: threading.Event, rpc_token: str, dispatch=None):
    """Accept one client and serve newline-delimited JSON requests until it disconnects, idles
    300s, or the call limit is reached. ``tool_call_counter`` is a mutable ``[int]``. ``dispatch``
    overrides how an allowed, budgeted call runs: per-call sandboxes use the default (the thread
    carries the cell's context); session kernels rebind each call to the CURRENT cell's authority.
    """
    if dispatch is None:
        dispatch = _default_dispatch(task_id)
    conn = None
    try:
        server_sock.settimeout(0.05)
        while not stop_event.is_set():
            try:
                conn, _ = server_sock.accept()
                break
            except TimeoutError:
                continue
        if conn is None:
            return
        conn.settimeout(0.2)
        idle_deadline = time.monotonic() + 300
        buf = b""
        while not stop_event.is_set():
            try:
                chunk = conn.recv(65536)
            except TimeoutError:
                if time.monotonic() >= idle_deadline:
                    break
                continue
            idle_deadline = time.monotonic() + 300
            if not chunk:
                break
            buf += chunk
            oversized = False
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                if len(line) > MAX_RPC_REQUEST_BYTES:
                    oversized = True
                    break
                line = line.strip()
                if not line:
                    continue
                call_start = time.monotonic()
                try:
                    request = json.loads(line.decode("utf-8"))
                except (ValueError, RecursionError) as exc:  # also invalid UTF-8, a number too long to convert, nesting too deep
                    resp = tool_error(f"Invalid RPC request: {exc}")
                else:
                    resp = _handle_rpc_request(
                        request, allowed_tools=allowed_tools, tool_call_counter=tool_call_counter,
                        max_tool_calls=max_tool_calls, dispatch=dispatch, tool_call_log=tool_call_log,
                        call_start=call_start, where="sandbox",
                    ) if _rpc_token_ok(request, rpc_token) else tool_error("Unauthorized RPC request")
                # Tool results may contain surrogateescaped filesystem text.
                # JSON can represent lone surrogates as ``\\uXXXX`` escapes;
                # escaping them at the byte boundary keeps this persistent
                # RPC server alive without discarding the returned value.
                conn.sendall((str(resp) + "\n").encode("utf-8", errors="backslashreplace"))
            if oversized or len(buf) > MAX_RPC_REQUEST_BYTES:
                err_resp = tool_error(
                    f"RPC request too large: exceeds maximum allowed size ({MAX_RPC_REQUEST_BYTES} bytes)"
                )
                try:
                    conn.sendall((err_resp + "\n").encode("utf-8", errors="backslashreplace"))
                except OSError:
                    pass
                break
    except TimeoutError:
        logger.debug("RPC listener socket timeout")
    except OSError as e:
        logger.debug("RPC listener socket error: %s", e, exc_info=True)
    finally:
        if conn:
            try:
                conn.close()
            except OSError as e:
                logger.debug("RPC conn close error: %s", e)


_RPC_BATCH_MARKER = "__HERMES_RPC_BATCH_V1__"
_RPC_POLL_ACTIVE_INTERVAL = 0.02
_RPC_POLL_IDLE_MAX = 0.15


def _rpc_batch_poll_cmd(quoted_rpc_dir: str, max_req_read: int) -> str:
    """Build a single-RTT poll command that discovers, regular/non-symlink guards,
    size-caps, base64-streams, and removes RPC request files.

    Starts with ``ls -1 <dir>/req_*`` so legacy stubbed test environments that
    key off that prefix continue to return plain filenames cleanly.
    """
    return (
        f"ls -1 {quoted_rpc_dir}/req_* >/dev/null 2>&1 || true ; "
        f"printf '%s\\n' {_RPC_BATCH_MARKER} ; "
        f'for f in {quoted_rpc_dir}/req_* ; do '
        '[ -e "$f" ] || [ -L "$f" ] || continue ; '
        'case "$f" in *.tmp) continue ;; esac ; '
        'if test -f "$f" && test ! -L "$f" && test -r "$f" ; then '
        'pf=$(printf \'%s\' "$f" | base64 | tr -d \'\\r\\n\') ; '
        'printf \'DATA %s \' "$pf" ; '
        f'head -c {max_req_read} -- "$f" | base64 | tr -d \'\\r\\n\' ; '
        'if rm -f -- "$f" ; then '
        'printf \'\\nRM_OK %s\\n\' "$pf" ; '
        'else '
        'printf \'\\nRM_FAIL %s\\n\' "$pf" ; '
        'fi ; '
        'else '
        'rm -f -- "$f" 2>/dev/null || true ; '
        'fi ; '
        'done ; true'
    )


def _decode_b64_utf8(encoded: str) -> str | None:
    try:
        return base64.b64decode(encoded.encode("ascii")).decode("utf-8", errors="replace")
    except (binascii.Error, ValueError, UnicodeEncodeError):
        return None


def _parse_rpc_batch(output: str) -> list[tuple[str, bytes | None, bool]]:
    """Parse ``_RPC_BATCH_MARKER`` output into ``(req_file, raw_bytes_or_none, rm_ok)`` tuples."""
    lines = output.splitlines()
    entries: list[tuple[str, bytes | None, bool]] = []
    idx = 1
    while idx < len(lines):
        line = lines[idx]
        idx += 1
        if not line.startswith("DATA "):
            continue
        parts = line.split(" ", 2)
        if len(parts) < 2:
            continue
        pf = parts[1]
        data_b64 = parts[2] if len(parts) == 3 else ""
        req_file = _decode_b64_utf8(pf)
        rm_ok = False
        if idx < len(lines):
            status_line = lines[idx]
            if status_line == f"RM_OK {pf}":
                rm_ok = True
                idx += 1
            elif status_line == f"RM_FAIL {pf}":
                rm_ok = False
                idx += 1
        if not req_file:
            continue
        try:
            raw_bytes = base64.b64decode(data_b64.encode("ascii")) if data_b64 else b""
        except (binascii.Error, ValueError, UnicodeEncodeError):
            raw_bytes = None
        entries.append((req_file, raw_bytes, rm_ok))
    return entries


def _validate_rpc_payload(req_file: str, raw_bytes: bytes, rpc_token: str) -> tuple[dict, str] | None:
    """Validate size cap, UTF-8/JSON, token, and seq; return ``(request, res_name)`` or None."""
    if len(raw_bytes) > MAX_RPC_REQUEST_BYTES:
        logger.warning("Oversized RPC request in %s (exceeds %d bytes)",
                       req_file, MAX_RPC_REQUEST_BYTES)
        return None
    try:
        raw_text = raw_bytes.decode("utf-8")
        request = json.loads(raw_text)
    except (ValueError, TypeError, RecursionError):
        logger.debug("Malformed RPC request in %s", req_file)
        return None
    if not _rpc_token_ok(request, rpc_token):
        logger.debug("Unauthorized RPC request in %s", req_file)
        return None
    seq = request.get("seq", 0)
    if type(seq) is not int or not (0 <= seq <= 999_999):
        # Reject bools (subclass of int), negative ints, and oversized
        # values that cannot form a valid res_NNNNNN name.
        logger.debug("RPC request with malformed seq in %s", req_file)
        return None
    req_base = req_file.rsplit("/", 1)[-1]
    tag_match = _REQ_TAG_RE.fullmatch(req_base)
    if tag_match is not None:
        if int(tag_match.group(2)) != seq:
            logger.debug("RPC request seq mismatch in %s (payload seq=%d)", req_file, seq)
            return None
        res_name = f"res_{tag_match.group(1)}_{seq:06d}"
    else:
        res_name = f"res_{seq:06d}"
    return request, res_name


def _send_reply(env, path: str, tool_result: str) -> str:
    """Write one reply for the waiting script. A backend that cannot take a multi-megabyte result
    gets a short error instead: with no reply file the script waits out its whole RPC timeout. Returns
    that error, or an empty string."""
    try:
        write_result = _remote_write(env, path, tool_result, atomic=True, timeout=60)
        failed = write_result is not None and (
            not isinstance(write_result, dict) or write_result.get("returncode", 0) != 0
        )
    except Exception:
        logger.warning("execute_code: sending a %d-character result raised", len(tool_result), exc_info=True)
        failed = True
    if not failed:
        return ""
    logger.warning("execute_code: a %d-character result could not be sent to the sandbox", len(tool_result))
    error = (f"The call ran, but its {len(tool_result):,}-character result could not be sent back to this script. "
             "Do not repeat a call that changes something. Write large output to a file in the sandbox and read it there.")
    try:
        _remote_write(env, path, tool_error(error), atomic=True, timeout=30)
    except Exception:
        logger.warning("execute_code: fallback error reply for %s raised", path, exc_info=True)
    return error


def _dispatch_and_write_rpc_response(
    env, rpc_dir: str, res_name: str, request: dict, *, allowed_tools: frozenset,
    tool_call_counter: list, max_tool_calls: int, dispatch, tool_call_log: list,
    call_start: float,
) -> None:
    logged = len(tool_call_log)
    tool_result = _handle_rpc_request(
        request, allowed_tools=allowed_tools, tool_call_counter=tool_call_counter,
        max_tool_calls=max_tool_calls, dispatch=dispatch, tool_call_log=tool_call_log,
        call_start=call_start, where="remote sandbox",
    )
    # Atomic (tmp + rename) and owner-only; results carry tool output
    # on a shared-host backend.
    # Lone surrogates (surrogateescaped text) become JSON \\uXXXX
    # escapes; a strict encode would leave the request in place and
    # replay the tool call every poll cycle.
    tool_result = str(tool_result).encode("utf-8", "backslashreplace").decode("utf-8")
    undelivered = outside_script_stop(_send_reply, env, f"{rpc_dir}/{res_name}", tool_result)
    if undelivered and len(tool_call_log) > logged:  # the script may ignore it; the agent must not
        tool_call_log[-1].setdefault("error", undelivered)


def _process_legacy_rpc_files(
    env, rpc_dir: str, output: str, *, max_req_read: int, allowed_tools: frozenset,
    tool_call_counter: list, max_tool_calls: int, dispatch, tool_call_log: list,
    stop_event: threading.Event, rpc_token: str,
) -> bool:
    """Per-file read/remove path used when the backend returns plain ``ls -1`` filenames."""
    run = functools.partial(outside_script_stop, env.execute)
    req_files = sorted(f for f in (line.strip() for line in output.split("\n"))
                       if f and not f.endswith(".tmp") and "/req_" in f)
    had_work = bool(req_files)
    for req_file in req_files:
        if stop_event.is_set():
            break
        call_start = time.monotonic()
        quoted_req_file = shlex.quote(req_file)
        # Guard against FIFOs, symlinks, and unbounded files before reading.
        read_result = run(
            f"test -f {quoted_req_file} && test ! -L {quoted_req_file} "
            f"&& head -c {max_req_read} -- {quoted_req_file}",
            cwd="/", timeout=10,
        )
        if not isinstance(read_result, dict) or read_result.get("returncode", 1) != 0:
            logger.debug("Skipping unreadable/non-regular RPC request %s", req_file)
            run(f"rm -f {quoted_req_file}", cwd="/", timeout=5)
            continue
        raw_output = read_result.get("output", "")
        if not isinstance(raw_output, str):
            logger.debug("Malformed RPC request output type in %s", req_file)
            run(f"rm -f {quoted_req_file}", cwd="/", timeout=5)
            continue
        validated = _validate_rpc_payload(req_file, raw_output.encode("utf-8", errors="replace"), rpc_token)
        if validated is None:
            run(f"rm -f {quoted_req_file}", cwd="/", timeout=5)
            continue
        request, res_name = validated
        # Consume the request before dispatch AND verify removal succeeded so a
        # failed rm -f or failed _remote_write can never replay the tool call.
        rm_result = run(f"rm -f {quoted_req_file}", cwd="/", timeout=5)
        if not isinstance(rm_result, dict) or rm_result.get("returncode", 1) != 0:
            logger.warning("Refusing to dispatch RPC request %s: rm -f failed (%r)",
                           req_file, rm_result)
            continue
        _dispatch_and_write_rpc_response(
            env, rpc_dir, res_name, request, allowed_tools=allowed_tools,
            tool_call_counter=tool_call_counter, max_tool_calls=max_tool_calls,
            dispatch=dispatch, tool_call_log=tool_call_log, call_start=call_start,
        )
    return had_work


def _rpc_poll_loop(env, rpc_dir: str, task_id: str, tool_call_log: list, tool_call_counter: list,
                   max_tool_calls: int, allowed_tools: frozenset, stop_event: threading.Event,
                   rpc_token: str, session_id=None, turn_id=None, conversation_id=None,
                   *, initial_delay: float = 0.0):
    """Poll the remote filesystem for request files and answer them. Background thread; each
    ``env.execute()`` is an independent process, so this is safe alongside the script-execution
    thread. Malformed or unauthorized requests are removed without a response. A stop of the script reaches
    the dispatched calls only: an interrupted bridge command would lose a reply or leave its request to run again."""
    if initial_delay > 0 and stop_event.wait(initial_delay):
        return
    dispatch = _default_dispatch(task_id, session_id, turn_id, conversation_id)
    run = functools.partial(outside_script_stop, env.execute)
    poll_interval = _RPC_POLL_ACTIVE_INTERVAL
    quoted_rpc_dir = shlex.quote(rpc_dir)
    max_req_read = MAX_RPC_REQUEST_BYTES + 1
    batch_cmd = _rpc_batch_poll_cmd(quoted_rpc_dir, max_req_read)
    while not stop_event.is_set():
        had_work = False
        try:
            ls_result = run(batch_cmd, cwd="/", timeout=15)
            output = ls_result.get("output", "") if isinstance(ls_result, dict) else ""
            if output.startswith(_RPC_BATCH_MARKER):
                entries = _parse_rpc_batch(output)
                had_work = bool(entries)
                for req_file, raw_bytes, rm_ok in entries:
                    call_start = time.monotonic()
                    if not rm_ok:
                        logger.warning("Refusing to dispatch RPC request %s: rm -f failed", req_file)
                        continue
                    if raw_bytes is None:
                        logger.debug("Malformed RPC base64 payload in %s", req_file)
                        continue
                    validated = _validate_rpc_payload(req_file, raw_bytes, rpc_token)
                    if validated is None:
                        continue
                    request, res_name = validated
                    _dispatch_and_write_rpc_response(
                        env, rpc_dir, res_name, request, allowed_tools=allowed_tools,
                        tool_call_counter=tool_call_counter, max_tool_calls=max_tool_calls,
                        dispatch=dispatch, tool_call_log=tool_call_log, call_start=call_start,
                    )
            else:
                stripped = output.strip()
                if stripped:
                    had_work = _process_legacy_rpc_files(
                        env, rpc_dir, stripped, max_req_read=max_req_read,
                        allowed_tools=allowed_tools, tool_call_counter=tool_call_counter,
                        max_tool_calls=max_tool_calls, dispatch=dispatch,
                        tool_call_log=tool_call_log, stop_event=stop_event, rpc_token=rpc_token,
                    )
        except Exception as e:
            if not stop_event.is_set():
                logger.debug("RPC poll error: %s", e, exc_info=True)
        if had_work:
            poll_interval = _RPC_POLL_ACTIVE_INTERVAL
        else:
            poll_interval = min(poll_interval * 1.4, _RPC_POLL_IDLE_MAX)
        if not stop_event.is_set():
            stop_event.wait(poll_interval)
