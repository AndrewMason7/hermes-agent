"""Work bounds for :mod:`approval.detection.patterns`'s shell scanners, and the budgeted lexer itself.

Two limits:

- the real ``$(`` nesting of the command as its author quoted it (``substitution_depth``), a
  hardline ``command parser limit exceeded`` refusal, and
- the steps the shell scanners take during one detection call (``parser_budget``), which ends the
  scan unfinished; the approval gates then ask for a one-shot approval (``record_scan``). Normalization
  strips escapes (``\\$\\(`` becomes ``$(``, ``\\"`` a bare quote), so the text the scanners walk
  can nest, or fail to close, far deeper than the shell ever would. Counting that nesting
  syntactically either hardline-blocks ordinary scripts (one ``\\"`` per line stacked a level) or
  misses spellings that stall; charging the scanners' actual work bounds the stall itself.

``_scan_shell`` (the one quote/escape state machine behind every scanner) and its substitution-end
finders live here because they are where that work is charged.
"""

from __future__ import annotations
import contextlib
import contextvars
import hashlib
import re
import threading
from typing import Any

from approval.detection.ansi_c import _is_shell_comment_start

# Scanner steps allowed per detection call: one per character lexed, or handed to shlex by a word
# pass; ~3.5M steps run per second. A fixed ~1 s plus a linear allowance per command char: ordinary
# scripts cost under ~10 steps per char (a 90 KB loop script: ~0.8M), and even quote shapes whose
# normalized text never closes a `$(` (one `\"` per line) stay inside it for ~300 lines. Only the
# super-linear rescans the #7485 stalls need (thousands of steps per char) run it out.
MAX_SCAN_UNITS, SCAN_UNITS_PER_CHAR = 4_000_000, 16

_active: contextvars.ContextVar[_Budget | None] = contextvars.ContextVar("approval_parser_budget", default=None)


class ParserBudgetExceeded(Exception):
    """One detection call spent more than its scanner budget."""


class _Budget:
    __slots__ = ("memo", "memo_cold_spent", "memo_cost", "remaining")

    def __init__(self, limit: int) -> None:
        self.remaining = limit
        # (fn, *args) -> result of a pure scanner call: every command-start and word pass re-asks
        # for the same substitution ends and command words, and only a fresh call is real work.
        self.memo: dict[tuple, object] = {}
        # Logical scanner cost recorded for memo_preserve_cost entries so caching does not weaken
        # budget-trip tests (test_guard_invariants, test_approval_detection_backtracking).
        self.memo_cost: dict[tuple, int] = {}
        # One-time scanner units spent inside plain memo() misses (e.g. _scan_dollar_paren_end);
        # subtracted from outer memo_preserve_cost repeat charges because uncached repeat calls
        # would hit plain memo() for 1 unit rather than re-paying the cold scan.
        self.memo_cold_spent = 0

    def spend(self, units: int) -> None:
        self.remaining -= units
        if self.remaining < 0:
            raise ParserBudgetExceeded


@contextlib.contextmanager
def parser_budget(command: str):
    """Bound the scanner work of one detection call on *command*; a nested call shares the outer budget."""
    if _active.get() is not None:
        yield
        return
    token = _active.set(_Budget(MAX_SCAN_UNITS + SCAN_UNITS_PER_CHAR * len(command)))
    try:
        yield
    finally:
        _active.reset(token)


def active() -> _Budget | None:
    return _active.get()


def charge(units: int) -> None:
    """Spend *units* of the active budget (no-op outside one); raises once it is spent."""
    budget = _active.get()
    if budget is not None:
        budget.spend(units)


def memo(fn, *args):
    """``fn(*args)`` for a pure *fn*, memoized for the active detection call (a plain call outside
    one). A repeat costs one unit; the work of a fresh call is charged by the scanners it runs."""
    budget = _active.get()
    if budget is None:
        return fn(*args)
    key = (fn, *args)
    if key not in budget.memo:
        before = budget.remaining
        saved_cold = budget.memo_cold_spent
        budget.memo[key] = fn(*args)
        own_cold = (before - budget.remaining) - (budget.memo_cold_spent - saved_cold)
        if own_cold > 0:
            budget.memo_cold_spent += own_cold
    budget.spend(1)
    return budget.memo[key]


def memo_preserve_cost(fn, *args):
    """Like :func:`memo`, but replays the first call's scanner-unit charge on cache hits so
    skipping redundant work never alters ``ParserBudgetExceeded`` boundaries."""
    budget = _active.get()
    if budget is None:
        return fn(*args)
    key = (fn, *args)
    if key not in budget.memo:
        before = budget.remaining
        saved_cold = budget.memo_cold_spent
        result = fn(*args)
        budget.memo[key] = result
        net = (before - budget.remaining) - (budget.memo_cold_spent - saved_cold)
        budget.memo_cost[key] = max(1, net)
        return result
    budget.spend(budget.memo_cost[key])
    return budget.memo[key]


# Whether the last hardline scan of a command finished, and the disks it saw overwritten, so the dangerous
# scan and the approval gate that follow it in the same guard pass need not repeat that (up to ~1.5 s) scan.
DiskWipes = tuple[tuple[str, tuple[str, ...]], ...]  # (approval key, disks named) per finding
_scans: dict[bytes, tuple[bool, DiskWipes]] = {}
_scans_lock = threading.Lock()
_MAX_RECORDED_SCANS = 256

_variants_cache: dict[tuple, tuple[tuple[str, ...], bool]] = {}
_variants_lock = threading.Lock()
_MAX_VARIANTS_CACHE = 32


def _scan_key(command: str) -> bytes:
    return hashlib.sha256(command.encode("utf-8", "surrogatepass")).digest()


def get_cached_variants(kind: str, command: str, env_key: tuple) -> tuple[tuple[str, ...], bool] | None:
    """Return a cached ``(variants, capped)`` tuple if a prior full scan completed, else None."""
    key = (kind, _scan_key(command), len(command), env_key, MAX_SCAN_UNITS, SCAN_UNITS_PER_CHAR)
    with _variants_lock:
        return _variants_cache.get(key)


def store_cached_variants(kind: str, command: str, env_key: tuple, variants: tuple[str, ...], capped: bool) -> None:
    """Commit completed detection variants ONLY after the full caller scan finished without hitting
    ``ParserBudgetExceeded`` or ``RecursionError``, so a half-scanned command can never become cheaper
    on a retry and silently flip from unread to read."""
    key = (kind, _scan_key(command), len(command), env_key, MAX_SCAN_UNITS, SCAN_UNITS_PER_CHAR)
    result = (variants, capped)
    with _variants_lock:
        _variants_cache.pop(key, None)
        _variants_cache[key] = result
        while len(_variants_cache) > _MAX_VARIANTS_CACHE:
            del _variants_cache[next(iter(_variants_cache))]


def cached_variants(kind: str, command: str, env_key: tuple, build):
    """Cache completed detection-variant tuples across the sequential guard calls for one command."""
    hit = get_cached_variants(kind, command, env_key)
    if hit is not None:
        return hit
    capped: list[str] = []
    variants = tuple(build(capped))
    store_cached_variants(kind, command, env_key, variants, bool(capped))
    return (variants, bool(capped))


def record_scan(command: str, complete: bool, wipes: DiskWipes = ()) -> None:
    """Remember whether the hardline scan of *command* read all of it, and the disk wipes it found."""
    with _scans_lock:
        _scans.pop(_scan_key(command), None)
        _scans[_scan_key(command)] = (complete, wipes)
        while len(_scans) > _MAX_RECORDED_SCANS:
            del _scans[next(iter(_scans))]


def recorded_scan(command: str) -> bool | None:
    """Whether the last recorded scan of *command* finished, or None."""
    with _scans_lock:
        return _scans.get(_scan_key(command), (None, ()))[0]


def recorded_wipes(command: str) -> DiskWipes | None:
    """The disk wipes the last recorded scan of *command* found, or None when none is recorded."""
    with _scans_lock:
        return _scans.get(_scan_key(command), (None, None))[1]


_HEREDOC_RE = re.compile(r"""<<(-?)[ \t]*((?:'[^'\n]*'|"[^"\n]*"|\\.|[^\s;&|<>()'"\\])+)""")


def _quoted_heredoc_body_spans(
    command: str, newline: int, pending: list[tuple[str, bool, bool]]
) -> list[tuple[int, int]]:
    """Bodies of quoted-delimiter heredocs, even after earlier unquoted bodies.

    Heredoc bodies follow their redirections in order. Only quoted ones are skipped by the
    substitution-depth walk: unquoted bodies still expand command substitutions. In an unquoted
    body bash joins a backslash-newline before it compares a line with the delimiter, so `a\\`
    then `D` is the body line `aD`, not the end of a `<<D` body: matching physical lines would
    end that body early and skip the rest of it, expanding nesting included, as a quoted one.
    """
    spans: list[tuple[int, int]] = []
    for delimiter, strip_tabs, quoted in pending:
        body_start = newline + 1
        line = ""
        while newline < len(command):
            end = command.find("\n", newline + 1)
            end = len(command) if end < 0 else end
            line += command[newline + 1:end]
            newline = end
            if not quoted and end < len(command) and (len(line) - len(line.rstrip("\\"))) % 2:
                line = line[:-1]  # a continuation: the next physical line belongs to this one
                continue
            if (line.lstrip("\t") if strip_tabs else line) == delimiter:
                break
            line = ""
        if quoted:
            spans.append((body_start, newline))
        if newline == len(command):
            break
    return spans


def substitution_depth(command: str) -> int:
    """Deepest ``$(`` nesting under shell quoting of the raw command: a quoted ``)`` or ``$(``
    is data, ``\\"`` inside double quotes is one literal quote, and double quotes nest per level.
    A single-quoted region is literal at its level but is also measured as its own script on top
    of the current depth (a ``-c`` payload runs it); its quote state never leaks out. A comment and
    the body of a quoted-delimiter heredoc (``<<'E'``, ``<<"E"``, ``<<\\E``) are data too; an
    unquoted-delimiter body expands ``$(`` and is counted."""
    frames: list[list[Any]] = [[None, 0, False]]  # per open `$(`: [quote state, unquoted `(` count, is `$((`]
    heredocs: list[tuple[str, bool, bool]] = []  # delimiter, strip-tabs flag, quoted flag
    skip_spans: list[tuple[int, int]] = []
    deepest, i, n = 0, 0, len(command)
    while i < n:
        if skip_spans and i == skip_spans[0][0]:
            i = skip_spans.pop(0)[1]
            continue
        char, frame = command[i], frames[-1]
        # A `#` glued to a `)` that closes `$(`/`$((` is inside the same word, so it is literal and
        # what follows runs. Not telling that `)` from a subshell or case `)` here only over-counts.
        if (char == "#" and frame[0] is None and command[i - 1:i] != ")"
                and _is_shell_comment_start(command, i)):
            i = command.find("\n", i)
            if i < 0:
                break
            continue
        if command.startswith("<<<", i):  # a here-string, not a heredoc
            i += 3
            continue
        # `$((1<<'E'))` is a shift. A misread elsewhere hides nesting only from this count; the scan
        # budget still bounds what the scanners then walk.
        if char == "<" and frame[0] is None and not frame[2] and (match := _HEREDOC_RE.match(command, i)):
            word = match[2]
            quoted = any(c in word for c in "'\"\\")
            delimiter = re.sub(r"\\(.)", r"\1", word).replace("'", "").replace('"', "")
            heredocs.append((delimiter, bool(match[1]), quoted))
            i = match.end()
            continue
        if char == "\n" and frame[0] is None and heredocs:
            # A quoted body stays inert even if an earlier heredoc delimiter was unquoted.
            skip_spans.extend(_quoted_heredoc_body_spans(command, i, heredocs))
            heredocs.clear()
        if char == "'" and frame[0] is None:
            end = command.find("'", i + 1)
            end = n if end < 0 else end
            deepest = max(deepest, len(frames) - 1 + substitution_depth(command[i + 1:end]))
            i = end
        elif char == "\\":
            i += 1
        elif char == "$" and command.startswith("(", i + 1):
            frames.append([None, 0, command.startswith("((", i + 1)])
            deepest = max(deepest, len(frames) - 1)
            i += 1
        elif frame[0] == '"':
            frame[0] = None if char == '"' else '"'
        elif char == '"':
            frame[0] = char
        elif char == "(":
            frame[1] += 1
        elif char == ")":
            if frame[1]:
                frame[1] -= 1
            elif len(frames) > 1:
                frames.pop()
        i += 1
    return deepest


def _scan_shell(text: str, start: int = 0, end: int | None = None, *, subst: str = "",
                brace: bool = False, stop_unterminated: bool = False, naive_backtick: bool = False,
                comments: bool = False):
    """Yield ``(kind, i, j, quote)`` lexical steps over ``text[start:end]`` without expanding.

    The single quote/escape state machine behind every detection scanner. ``kind`` is ``"char"``
    (one char), ``"esc"`` (backslash + the char it escapes; never inside single quotes), ``"quote"``
    (an opening/closing quote char) or ``"subst"`` (a ``$(...)`` / backtick / ``${...}`` span);
    With *comments*, ``"comment"`` spans are skipped without interpreting their quote syntax.
    ``quote`` is the state the step was read in (``None``, ``'`` or ``"``). Substitutions are
    recognized unquoted when ``"u"`` is in *subst*, inside double quotes when ``"q"`` is; *brace*
    adds unquoted ``${...}``. An unterminated substitution falls through as plain chars unless
    *stop_unterminated*, which yields ``("subst", i, None, quote)`` and ends the scan (the caller
    descends to *end* itself). *naive_backtick* closes a backtick at the next backtick even if
    escaped (the quoted-prose masker's historical behavior)."""
    n = len(text) if end is None else end
    quote: str | None = None
    i = start
    budget = active()
    subst_u = "u" in subst
    subst_q = "q" in subst
    has_subst = subst_u or subst_q
    while i < n:
        if budget is not None:  # one unit per lexed char; inline, this loop is the hot path
            budget.remaining -= 1
            if budget.remaining < 0:
                raise ParserBudgetExceeded
        ch = text[i]
        kind, j = "char", i + 1
        if comments and quote is None and ch == "#" and _is_shell_comment_start(text, i):
            j = text.find("\n", i, n)
            kind, j = "comment", (n if j < 0 else j)
        elif quote != "'" and ch == "\\" and i + 1 < n:
            kind, j = "esc", i + 2
        elif ch == quote or (quote is None and (ch == "'" or ch == '"')):
            kind = "quote"
        elif has_subst and quote != "'" and (subst_q if quote else subst_u) and (
            ch == "`" or (ch == "$" and i + 1 < n and (
                text[i + 1] == "(" or (brace and not quote and text[i + 1] == "{")
            ))
        ):
            if ch == "`":
                close = text.find("`", i + 1) + 1 or None if naive_backtick else _scan_backtick_end(text, i)
            elif text[i + 1] == "(":
                close = _scan_dollar_paren_end(text, i)
            else:
                close = text.find("}", i + 2) + 1 or None
            if close is not None:
                kind, j = "subst", close
            elif stop_unterminated:
                yield ("subst", i, None, quote)
                return
        yield (kind, i, j, quote)
        if kind == "quote":
            quote = None if quote else ch
        i = j


def _scan_dollar_paren_end(command: str, start: int) -> int | None:
    """Return the offset after a balanced ``$(...)`` command substitution."""
    return memo(_dollar_paren_end, command, start)


_DOLLAR_PAREN_PLAIN_RE = re.compile(r"[^'\"\\$)]+")
_SINGLE_QUOTE_PLAIN_RE = re.compile(r"[^']+")
_DOUBLE_QUOTE_PLAIN_RE = re.compile(r"[^\"\\]+")


def _dollar_paren_end(command: str, start: int) -> int | None:
    depth = 1
    i, n = start + 2, len(command)
    quote: str | None = None
    budget = active()
    while i < n:
        plain_re = (
            _DOLLAR_PAREN_PLAIN_RE if quote is None
            else (_SINGLE_QUOTE_PLAIN_RE if quote == "'" else _DOUBLE_QUOTE_PLAIN_RE)
        )
        m = plain_re.match(command, i)
        if m is not None:
            j = m.end()
            if budget is not None:
                budget.remaining -= j - i
                if budget.remaining < 0:
                    raise ParserBudgetExceeded
            i = j
            continue
        if budget is not None:
            budget.remaining -= 1
            if budget.remaining < 0:
                raise ParserBudgetExceeded
        ch = command[i]
        if quote != "'" and ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == quote or (quote is None and ch in "'\""):
            quote = None if quote else ch
            i += 1
            continue
        if quote is None:
            if ch == "$" and i + 1 < n and command[i + 1] == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    return i + 1
        i += 1
    return None


def _scan_backtick_end(command: str, start: int) -> int | None:
    return memo(_backtick_end, command, start)


def _backtick_end(command: str, start: int) -> int | None:
    # Backticks have no quote awareness: only a backslash escapes the next char.
    match = re.compile(r"(?:\\.|[^`\\])*`", re.DOTALL).match(command, start + 1)
    charge((match.end() if match else len(command)) - start)
    return match.end() if match else None


_WS_RE = re.compile(r"\s*")
_TOP_SEG_PLAIN_RE = re.compile(r"[^'\"\\#;&|\n]+")
_WORD_PLAIN_RE = re.compile(r"[^\s;&|<>()'\"\\$`]+")
_CMD_START_PLAIN_RE = re.compile(r"[^'\"\\#$`({;&|\n]+")
_CMD_START_DOUBLE_RE = re.compile(r"[^\"\\$`]+")
_SEG_PLAIN_RE = re.compile(r"[^'\"\\#;$&|<>\n)`]+")
_MASK_PLAIN_RE = re.compile(r"[^'\"\\]+")


def _charge_span(budget: _Budget | None, count: int) -> None:
    if budget is not None:
        budget.remaining -= count
        if budget.remaining < 0:
            raise ParserBudgetExceeded


def _skip_ws(command: str, pos: int) -> int:
    m = _WS_RE.match(command, pos)
    return m.end() if m is not None else pos


def _unquoted_subst_end(command: str, i: int) -> int | None:
    ch = command[i]
    if ch == "`":
        return _scan_backtick_end(command, i)
    if ch == "$" and i + 1 < len(command):
        nxt = command[i + 1]
        if nxt == "(":
            return _scan_dollar_paren_end(command, i)
        if nxt == "{":
            return command.find("}", i + 2) + 1 or None
    return None


def _mask_quoted_prose_fast(command: str) -> str:
    n = len(command)
    if "'" not in command and '"' not in command:
        charge(n)
        return command
    budget = active()
    parts: list[str] = []
    i, quote = 0, None
    while i < n:
        plain_re = _MASK_PLAIN_RE if quote is None else (_SINGLE_QUOTE_PLAIN_RE if quote == "'" else _CMD_START_DOUBLE_RE)
        m = plain_re.match(command, i)
        if m is not None:
            j = m.end()
            _charge_span(budget, j - i)
            parts.append(command[i:j] if quote is None else " " * (j - i))
            i = j
            continue
        _charge_span(budget, 1)
        ch = command[i]
        if quote != "'" and ch == "\\" and i + 1 < n:
            parts.append(command[i:i + 2] if quote is None else "  ")
            i += 2
            continue
        if ch == quote or (quote is None and (ch == "'" or ch == '"')):
            parts.append(ch)
            quote = None if quote else ch
            i += 1
            continue
        if quote == '"' and (ch == "`" or command.startswith("$(", i)):
            close = (command.find("`", i + 1) + 1 or None) if ch == "`" else _scan_dollar_paren_end(command, i)
            if close is not None:
                parts.append(command[i:close])
                i = close
                continue
        parts.append(ch if quote is None else " ")
        i += 1
    return "".join(parts)


def _top_level_shell_segments_fast(command: str) -> tuple[str, ...]:
    n = len(command)
    budget = active()
    segments: list[str] = []
    start = i = 0
    quote: str | None = None
    while i < n:
        plain_re = _TOP_SEG_PLAIN_RE if quote is None else (_SINGLE_QUOTE_PLAIN_RE if quote == "'" else _DOUBLE_QUOTE_PLAIN_RE)
        m = plain_re.match(command, i)
        if m is not None:
            j = m.end()
            _charge_span(budget, j - i)
            i = j
            continue
        _charge_span(budget, 1)
        ch = command[i]
        if quote is None and ch == "#" and _is_shell_comment_start(command, i):
            j = command.find("\n", i, n)
            j = n if j < 0 else j
            if start < i:
                segments.append(command[start:i])
            start = i = j
            continue
        if quote != "'" and ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == quote or (quote is None and (ch == "'" or ch == '"')):
            quote = None if quote else ch
            i += 1
            continue
        if quote is None and ch in ";&|\n":
            if start < i:
                segments.append(command[start:i])
            start = i + 1
        i += 1
    if start < n:
        segments.append(command[start:])
    return tuple(segments)


def _read_shell_word_fast(command: str, pos: int) -> tuple[int, int, str]:
    n = len(command)
    start = i = _skip_ws(command, pos)
    if i >= n:
        return (start, start, "")
    budget = active()
    quote: str | None = None
    while i < n:
        plain_re = _WORD_PLAIN_RE if quote is None else (_SINGLE_QUOTE_PLAIN_RE if quote == "'" else _DOUBLE_QUOTE_PLAIN_RE)
        m = plain_re.match(command, i)
        if m is not None:
            j = m.end()
            _charge_span(budget, j - i)
            i = j
            continue
        _charge_span(budget, 1)
        ch = command[i]
        if quote != "'" and ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == quote or (quote is None and (ch == "'" or ch == '"')):
            quote = None if quote else ch
            i += 1
            continue
        if quote is None:
            close = _unquoted_subst_end(command, i)
            if close is not None:
                i = close
                continue
            if ch.isspace() or ch in ";&|<>()":
                break
        i += 1
    return (start, i, command[start:i])


def _scan_command_starts_span(command: str, starts: list[int], start: int, end: int) -> None:
    budget = active()
    i, quote = start, None
    while i < end:
        plain_re = _CMD_START_PLAIN_RE if quote is None else (_SINGLE_QUOTE_PLAIN_RE if quote == "'" else _CMD_START_DOUBLE_RE)
        m = plain_re.match(command, i, end)
        if m is not None:
            j = m.end()
            _charge_span(budget, j - i)
            i = j
            continue
        _charge_span(budget, 1)
        ch = command[i]
        if quote is None and ch == "#" and _is_shell_comment_start(command, i):
            j = command.find("\n", i, end)
            i = end if j < 0 else j
            continue
        if quote != "'" and ch == "\\" and i + 1 < end:
            i += 2
            continue
        if ch == quote or (quote is None and (ch == "'" or ch == '"')):
            quote = None if quote else ch
            i += 1
            continue
        if quote != "'" and (ch == "`" or (ch == "$" and i + 1 < len(command) and command[i + 1] == "(")):
            close = _scan_backtick_end(command, i) if ch == "`" else _scan_dollar_paren_end(command, i)
            inner = i + (1 if ch == "`" else 2)
            starts.append(inner)
            if close is None:
                _scan_command_starts_span(command, starts, inner, end)
                return
            _scan_command_starts_span(command, starts, inner, close - 1)
            i = close
            continue
        if quote is None:
            if ch in "(;\n" or (ch == "{" and (i == 0 or command[i - 1].isspace() or command[i - 1] in "(;&|)")):
                starts.append(i + 1)
            elif ch in "&|":
                step = 2 if i + 1 < end and command[i + 1] == ch else 1
                starts.append(i + step)
                i += step
                continue
        i += 1


_ASCII_ONLY_DESCRIPTIONS = frozenset({
    "invisible or bidirectional Unicode control character (possible obfuscation)",
})
_PATTERN_PREFILTERS: dict[str, tuple[str, ...]] = {
    "recursive delete of root filesystem": ("rm",),
    "recursive delete of drive root": ("rm", "remove-item", "ri", "rd", "rmdir", "del", "erase"),
    "recursive delete of system directory": ("rm",),
    "recursive delete of home directory": ("rm",),
    "format filesystem (mkfs)": ("mkfs",),
    "dd to raw block device": ("dd",),
    "redirect to raw block device": (">",),
    "fork bomb": (":()",),
    "kill all processes": ("kill",),
    "system shutdown/reboot": ("shutdown", "reboot", "halt", "poweroff"),
    "init 0/6 (shutdown/reboot)": ("init",),
    "systemctl poweroff/reboot": ("systemctl",),
    "telinit 0/6 (shutdown/reboot)": ("telinit",),
    "delete in root path": ("rm",),
    "recursive delete": ("rm",),
    "recursive delete (long flag)": ("rm",),
    "recursive delete (flags after operands)": ("rm",),
    "Windows cmd destructive delete": ("cmd",),
    "Windows PowerShell destructive delete": ("powershell", "pwsh"),
    "Windows PowerShell destructive delete (later in the script)": ("powershell", "pwsh"),
    "PowerShell encoded command execution": ("powershell", "pwsh"),
    "PowerShell destructive delete (Remove-Item)": ("remove-item",),
    "PowerShell destructive delete (alias after pipe)": ("|",),
    "Windows destructive delete (recursive/quiet switch)": ("del", "erase", "rd", "rmdir"),
    "pipe remote content to PowerShell (iwr | iex)": ("iex", "invoke-expression"),
    "execute remote content via Invoke-Expression": ("iex", "invoke-expression"),
    "force kill processes (taskkill /F)": ("taskkill",),
    "force kill processes (Stop-Process -Force)": ("stop-process",),
    "format filesystem (Format-Volume)": ("format-volume",),
    "wipe disk (Clear-Disk)": ("clear-disk",),
    "disk partitioning (diskpart)": ("diskpart",),
    "format drive (format.com)": ("format",),
    "wipe free space (cipher /w)": ("cipher",),
    "grant Everyone access (icacls)": ("icacls",),
    "reset ACLs recursively (icacls /reset)": ("icacls",),
    "delete volume shadow copies (vssadmin)": ("vssadmin",),
    "delete backups (wbadmin)": ("wbadmin",),
    "modify boot configuration (bcdedit /set)": ("bcdedit",),
    "registry delete (reg delete)": ("reg",),
    "registry value delete (Remove-ItemProperty -Force)": ("remove-itemproperty",),
    "registry write (reg add/import/copy/restore/load/unload)": ("reg",),
    "registry write (regedit /s silent .reg import)": ("regedit",),
    "registry write (sp/ni/Set-Item/New-Item on a registry path)": ("hkcu:", "hklm:", "hkcr:", "hku:", "hkcc:", "registry::"),
    "registry write (setx persistent environment variable)": ("setx",),
    "registry value write (Set-ItemProperty / New-ItemProperty)": ("itemproperty",),
    "force stop service (Stop-Service -Force)": ("stop-service",),
    "stop/delete service (sc)": ("sc",),
    "access to SSH keys (Windows path)": (".ssh",),
    "access to Hermes secrets (Windows path)": (".env",),
    "world/other-writable permissions": ("chmod",),
    "recursive world/other-writable (long flag)": ("chmod",),
    "recursive chown to root": ("chown",),
    "recursive chown to root (long flag)": ("chown",),
    "format filesystem": ("mkfs",),
    "disk copy": ("dd",),
    "write to block device": (">",),
    "SQL DROP": ("drop",),
    "SQL DELETE without WHERE": ("delete",),
    "SQL TRUNCATE": ("truncate",),
    "overwrite system config": ("/etc/", "/private/"),
    "stop/restart system service": ("systemctl",),
    "force kill processes": ("pkill",),
    "force kill processes (killall -KILL)": ("killall",),
    "force kill processes (killall -s KILL)": ("killall",),
    "kill processes by regex (killall -r)": ("killall",),
    "execute remote script via process substitution": ("curl", "wget"),
    "execute remote content via command substitution": ("curl", "wget"),
    "reverse shell via netcat -e/-c": ("nc", "ncat", "netcat"),
    "reverse shell via socat EXEC:/SYSTEM:": ("socat",),
    "cloud metadata endpoint access (instance credentials)": (
        "169.254.169.254", "100.100.100.200", "metadata.google.internal", "fd00:ec2::254",
    ),
    "pipe decoded content to shell (possible command obfuscation)": ("base64", "base32", "base16"),
    "pipe xxd-decoded content to shell (possible command obfuscation)": ("xxd",),
    "pipe tr-transformed output to shell (possible command obfuscation)": ("tr",),
    "pipe openssl-decoded content to shell (possible command obfuscation)": ("openssl",),
    "pipe a credential file into a curl/wget upload (possible exfiltration)": ("curl", "wget"),
    "overwrite system file via tee": ("tee",),
    "overwrite system file via redirection": (">",),
    "overwrite project env/config via tee": ("tee",),
    "overwrite project env/config via redirection": (">",),
    "xargs with rm": ("xargs",),
    "find -exec/-execdir rm": ("find",),
    "find dynamic shell word may expand to destructive flag": ("find",),
    "find -delete": ("find",),
    "dynamic shell word may expand to arbitrary program execution flag": ("rg", "sort", "ag", "man"),
    "stop/restart hermes gateway (kills running agents)": ("hermes",),
    "hermes update (restarts gateway, kills running agents)": ("hermes",),
    "docker with remote daemon redirect (-H/--host)": ("docker",),
    "docker with daemon redirect (--context: alternate daemon)": ("docker",),
    "docker context use (switches default daemon for future commands)": ("docker",),
    "podman with remote daemon redirect (--url/--connection/--identity)": ("podman",),
    "podman remote mode (-r/--remote: remote daemon)": ("podman",),
    "docker/podman daemon redirect via environment (DOCKER_HOST/CONTAINER_HOST)": (
        "docker_host=", "docker_context=", "container_host=", "container_connection=",
    ),
    "docker compose restart/stop/kill/down (container lifecycle)": ("docker",),
    "docker restart/stop/kill (container lifecycle)": ("docker",),
    "docker/podman rm (container destruction)": ("docker", "podman"),
    "docker compose rm (container destruction)": ("docker",),
    "docker/podman volume rm/prune (volume data destruction)": ("docker", "podman"),
    "docker/podman container/system prune, podman system reset (deletes stopped containers and unused data)": (
        "docker", "podman",
    ),
    "start gateway outside systemd (use 'systemctl --user restart hermes-gateway')": ("gateway",),
    "kill hermes/gateway process (self-termination)": ("pkill", "killall"),
    "kill process via pgrep/pidof expansion (self-termination)": ("kill",),
    "kill process via backtick pgrep/pidof expansion (self-termination)": ("kill",),
    "stop/restart hermes launchd service (kills running agents)": ("launchctl",),
    "copy/move file into system config path": ("cp", "mv", "install"),
    "overwrite project env/config file": ("cp", "mv", "install"),
    "copy/move file into sensitive credential/SSH/shell-rc path": ("cp", "mv", "install"),
    "create a file in a sensitive credential/SSH/shell-rc path": ("touch", "mkdir"),
    "link a file into a sensitive credential/SSH/shell-rc path": ("ln",),
    "delete/move/wipe Hermes home or session store": ("rm", "unlink", "shred", "truncate", "mv"),
    "overwrite Hermes session/credential store": ("cp", "install", "rsync", "dd", "tee", ">"),
    "modify Hermes session store via sqlite3": ("sqlite3",),
    "in-place edit of sensitive credential/SSH/shell-rc path": ("sed",),
    "in-place edit of sensitive credential/SSH/shell-rc path (long flag)": ("sed",),
    "in-place edit of sensitive credential/SSH/shell-rc path (perl/ruby)": ("perl", "ruby"),
    "in-place edit of system config": ("sed",),
    "in-place edit of system config (long flag)": ("sed",),
    "in-place edit of Hermes config/env": ("sed",),
    "in-place edit of Hermes config/env (long flag)": ("sed",),
    "in-place edit of Hermes config/env (perl/ruby)": ("perl", "ruby"),
    "shell execution via heredoc": ("<<",),
    "git reset --hard (destroys uncommitted changes)": ("git",),
    "git force push (rewrites remote history)": ("git",),
    "git force push short flag (rewrites remote history)": ("git",),
    "hermes config set approval settings": ("hermes",),
    "git clean with force (deletes untracked files)": ("git",),
    "git branch force delete": ("git",),
    "git branch force delete (long flags)": ("git",),
    "git branch force delete (long flags, force-first)": ("git",),
    "chmod +x followed by immediate execution": ("chmod",),
    "sudo with privilege flag (stdin/askpass/shell/list)": ("sudo",),
    "sudo with combined-flag privilege escalation": ("sudo",),
    "package manager uninstall": ("npm", "pnpm", "yarn", "pip", "brew"),
    "pipe remote content to shell": ("curl", "wget"),
    "reverse shell via /dev/tcp or /dev/udp redirect": (">", "<"),
}


def _prefilter_allows(description: str, text_lower: str) -> bool:
    if description in _ASCII_ONLY_DESCRIPTIONS:
        return not text_lower.isascii()
    hints = _PATTERN_PREFILTERS.get(description)
    if hints is None:
        return True
    return any(h in text_lower for h in hints)


def _shell_command_segment_fast(command: str, start: int) -> str:
    n = len(command)
    budget = active()
    i, end, quote, redirect_end = start, n, None, -1
    while i < n:
        plain_re = _SEG_PLAIN_RE if quote is None else (_SINGLE_QUOTE_PLAIN_RE if quote == "'" else _CMD_START_DOUBLE_RE)
        m = plain_re.match(command, i)
        if m is not None:
            j = m.end()
            _charge_span(budget, j - i)
            redirect_end = -1
            i = j
            continue
        _charge_span(budget, 1)
        ch = command[i]
        if quote is None and ch == "#" and _is_shell_comment_start(command, i):
            end = i
            break
        if quote != "'" and ch == "\\" and i + 1 < n:
            redirect_end = -1
            i += 2
            continue
        if ch == quote or (quote is None and (ch == "'" or ch == '"')):
            redirect_end = -1
            quote = None if quote else ch
            i += 1
            continue
        if quote != "'" and (ch == "`" or ch == "$"):
            close = _unquoted_subst_end(command, i) if quote is None else (
                _scan_dollar_paren_end(command, i) if ch == "$" and i + 1 < n and command[i + 1] == "("
                else (_scan_backtick_end(command, i) if ch == "`" else None)
            )
            if close is not None:
                redirect_end = -1
                i = close
                continue
        if quote is None:
            if (ch == "&" and (redirect_end == i or command.startswith(">", i + 1))) or (
                ch == "|" and redirect_end == i and i > 0 and command[i - 1] == ">"
            ):
                i += 1
                continue
            redirect_end = i + 1 if ch in "<>" else -1
            if ch in ";&|\n)`":
                end = i
                break
        else:
            redirect_end = -1
        i += 1
    return command[start:end].strip()
