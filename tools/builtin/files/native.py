"""In-process write primitives for the local POSIX backend.

``write_file`` asked the backend shell three questions per write (pre-write probe, atomic write,
sha256 verification): three ``bash`` spawns, ~100 ms on a warm host before any real work.  On the
local POSIX backend the file is on this host, so ``ShellFileOperations`` answers them here instead,
under the same gate as the native read path (``_native_read_enabled``; ``HERMES_NATIVE_FILE_READ=0``
turns both off).  Semantics mirror the shell scripts they replace; anything they cannot answer
(a FIFO, a device, an unexpected error) returns None and the caller takes the shell path.
"""
import contextlib
import difflib
import errno
import hashlib
import ntpath
import os
import re
import secrets
import stat
import subprocess
from pathlib import Path
from typing import Callable, Iterable, Mapping, Optional, Sequence

from hermes_platform.host.filesystems import is_mount_point
from tools.builtin.files.models import (
    _strip_terminal_fence_leaks,
    filename_match_key,
    skip_dense_prefix,
)

_UTF8_BOM = b"\xef\xbb\xbf"
# What both write lanes say after a directory target's path.
DIRECTORY_TARGET_ERROR = "is a directory, not a file. Pass the path of a file inside it."
# What both write lanes say after the path of a file its owner made read-only.
READ_ONLY_TARGET_ERROR = ("is marked read-only and was not changed. If the user wants it edited, "
                          "make it writable with `chmod u+w` and try again.")
# The shell writer's temp ($tmp) already has the mode of the target ($t), so `cat` would fail on it and name the
# temp, not the file.
READ_ONLY_SHELL_CHECK = ("[ -O \"$t\" ] && [ ! -w \"$tmp\" ] && { printf 'Permission denied: %s %s' \"$t\" "
                         f"'{READ_ONLY_TARGET_ERROR}'; exit 1; }}; ")


def _open_regular(path: str) -> Optional[int]:
    """fd of ``path`` when it is a regular file; None when missing; raises ``_NotRegular`` otherwise.
    One lookup with O_NONBLOCK, judged by fstat: a FIFO swapped in never blocks this thread."""
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise _NotRegular(path)
    return fd


class _NotRegular(OSError):
    pass


def probe(path: str, want_text: bool) -> Optional[tuple[bool, Optional[bytes]]]:
    """``(has_bom, body)`` for a write target: ``body`` is the whole file when ``want_text`` else its
    first 4 KB (the line-ending sample); ``(False, None)`` when the file is missing; None = ask the shell."""
    try:
        fd = _open_regular(path)
        if fd is None:
            return False, None
        with open(fd, "rb") as fh:
            data = fh.read() if want_text else fh.read(4096)
    except OSError:
        return None
    return data.startswith(_UTF8_BOM), data


def atomic_write_shell_script(
    q_parent: str,
    q_path: str,
    tmpl: str,
    *,
    expected_size: Optional[int] = None,
    hash_sentinel: Optional[str] = None,
) -> str:
    """POSIX shell script for atomic writes: resolves symlinks, refuses dirs/FIFOs/devices,
    keeps existing modes (or ``=rw`` minus umask on new files), checks transferred byte count
    when ``expected_size`` is given, and cleans up ``$tmp`` on exit.
    When ``hash_sentinel`` is given, emits a fenced post-``mv`` sha256 of ``"$t"`` without
    failing the committed write if hashing is unavailable."""
    size_check = (
        f'[ "$(wc -c < "$tmp")" -eq {expected_size} ] '
        '|| { echo "only part of the content arrived; the file was not changed" >&2; exit 1; }; '
        if expected_size is not None else ""
    )
    script = (
        "set -e; "
        f"d={q_parent}; t={q_path}; "
        'if [ -L "$t" ]; then '
        'rt="$(readlink -f "$t" 2>/dev/null || realpath "$t" 2>/dev/null || true)"; '
        'if [ -z "$rt" ]; then '
        'echo "Cannot write \'$t\': symlink target could not be resolved (loop or dangling link)." >&2; exit 1; '
        "fi; "
        't="$rt"; d="$(dirname "$t")"; '
        "fi; "
        f'if [ -d "$t" ]; then printf "%s" "$t {DIRECTORY_TARGET_ERROR}"; exit 1; '
        'elif [ -e "$t" ] && [ ! -f "$t" ]; then echo "Cannot write \'$t\': not a regular file (FIFO, socket, or device)." >&2; exit 1; fi; '
        'mkdir -p "$d"; '
        'tmp="$(mktemp -p "$d" ' + tmpl + ' 2>/dev/null '
        '|| mktemp "$d/.hermes-tmp.$$.XXXXXX" 2>/dev/null '
        '|| true)"; '
        '[ -n "$tmp" ] || { echo "atomic write: could not create temp file" >&2; exit 1; }; '
        'trap \'rm -f "$tmp"\' EXIT; '
        'if [ -e "$t" ]; then '
        'm="$(stat -c%a "$t" 2>/dev/null || stat -f%Lp "$t" 2>/dev/null || true)"; '
        '[ -n "$m" ] && chmod "$m" "$tmp" 2>/dev/null || true; '
        "fi; "
        f"{READ_ONLY_SHELL_CHECK}"
        'cat > "$tmp"; '
        f"{size_check}"
        'if [ ! -e "$t" ]; then chmod "=rw" "$tmp" 2>/dev/null || true; fi; '
        'mv -f -- "$tmp" "$t"; '
        "trap - EXIT"
    )
    if hash_sentinel:
        hash_cmd = sha256_shell_script('"$t"')
        script += f"; echo {hash_sentinel}; {hash_cmd} || true"
    return script


def read_capped(path: str, limit: int) -> Optional[bytes]:
    """Read in a child: closing even a hard link here could release our SQLite locks."""
    if not os.path.isabs(path):
        return None
    try:
        st = os.stat(path)
        if not stat.S_ISREG(st.st_mode) or not 0 < st.st_size <= limit:
            return None
        # One extra byte detects growth. Fall back to the backend on any size change.
        data = subprocess.check_output(
            ["/usr/bin/head", "-c", str(st.st_size + 1), "--", path],
            stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10, env={"LC_ALL": "C"},
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return data if len(data) == st.st_size else None


def write_refusal(path: str, moved: Sequence[str] = ()) -> Optional[str]:
    """Why ``atomic_write`` will not replace the file at ``path``, or None. ``moved``: the paths a patch moves it
    from first, oldest first. Its owner and mode are read there; the folder it ends up in decides the rest.

    Only the owner's own read-only mark counts. A file someone else owns (a container's leftover in the user's
    project) carries no such wish, so it is replaced wherever the folder lets this user replace it."""
    source = moved[0] if moved else path
    try:
        st, writable = os.stat(source), os.access(source, os.W_OK)
        me = os.geteuid()  # windows-footgun: ok (this writer runs on POSIX only)
        if st.st_uid == me and not writable and not st.st_mode & stat.S_IWUSR:
            return f"Permission denied: {source} {READ_ONLY_TARGET_ERROR}"
        if writable and not moved:
            return None
        # Asked here so a multi-file patch learns it before its first change, not from the failed rename.
        folders = [next(folder for folder in Path(entry_path(name)).parents if folder.is_dir())
                   for name in (*moved, path if moved else os.path.realpath(path))]
        parent = os.stat(folders[-1])
        copied = me != 0 and len({os.stat(folder).st_dev for folder in folders}) > 1  # `mv` leaves this user's copy
        if copied and not st.st_mode & stat.S_IWUSR:
            return f"Permission denied: {path} stays read-only after this move. Move it first, then `chmod u+w` it."
        created = folders[-1] != Path(entry_path(path if moved else os.path.realpath(path))).parent  # by the patch: this user's
        sticky = parent.st_mode & stat.S_ISVTX and not created and not copied and me not in (0, st.st_uid, parent.st_uid)
        read_only_mount = not writable and (st.st_uid == me or os.statvfs(source).f_flag & os.ST_RDONLY)
        if (sticky or read_only_mount or not os.access(folders[-1], os.W_OK | os.X_OK)
                or not moved and is_mount_point(os.path.realpath(path))):
            return f"{os.strerror(errno.EACCES)}: {path}"
    except OSError:
        pass  # missing, or in a folder this user cannot enter: the write itself reports it
    return None


def move_source_refusal(path: str) -> Optional[str]:
    """Moving an existing entry needs permission to remove it, independent of the later edit."""
    folder = os.path.dirname(entry_path(path))
    try:
        source = os.lstat(path)
        parent = os.stat(folder)
    except OSError:
        return None  # an earlier operation may be creating this entry
    sticky = parent.st_mode & stat.S_ISVTX and os.geteuid() not in (0, source.st_uid, parent.st_uid)  # windows-footgun: ok (POSIX native only)
    if sticky or not os.access(folder, os.W_OK | os.X_OK) or is_mount_point(entry_path(path)):
        return f"{os.strerror(errno.EACCES)}: {path}"
    return None


def entry_path(path: str) -> str:
    """The directory entry ``path`` names: links in its folder are followed, a link at ``path`` itself is not."""
    return os.path.join(os.path.realpath(os.path.dirname(path)), os.path.basename(path))


def uses_changed_link(path: str, links: Mapping[str, bool]) -> bool:
    """Whether ``path`` is, lies below, or reaches its file through one of ``links``: the entries where a patch put a
    link (True) or took one away (False; what the patch puts there next is no longer that link)."""
    entry = entry_path(path)
    if entry in links:
        return links[entry]
    for _ in range(40):  # Linux follows no more links than this
        if entry in links or any(placed and entry.startswith(link + os.sep) for link, placed in links.items()):
            return True
        if not os.path.islink(entry):
            break
        entry = entry_path(os.path.join(os.path.dirname(entry), os.readlink(entry)))
    return False


def is_read_only(path: str) -> bool:
    """Compatibility helper: True when ``write_refusal`` rejects writing to ``path``."""
    return write_refusal(path) is not None


def atomic_write(path: str, data: bytes) -> Optional[str]:
    """Replace ``path`` with ``data`` atomically; None on success, else an error message.

    Same contract as the shell script: a symlink target is written through (the link survives),
    parent directories are created, the temp file lives in the target's directory so the rename is
    atomic, an existing target's mode is kept and a new one gets the umask default (``O_CREAT`` with
    0o666 applies the process umask itself), and the temp is removed on every failure.

    The temp holds its final mode before the first byte lands: an existing target's temp is created
    0o600 and ``fchmod``-ed to the target's mode, so a private file's new contents are never readable
    through a wider temp (the shell script's ``mktemp`` 0600 temp gave the same guarantee).

    A rename needs only the directory's permission, so a file its owner made read-only is refused first
    (``write_refusal``)."""
    target = os.path.realpath(path) if os.path.islink(path) else path
    parent = os.path.dirname(target) or "."
    try:
        os.makedirs(parent, exist_ok=True)
        try:
            st = os.stat(target)
        except FileNotFoundError:
            mode: Optional[int] = None
        else:
            if stat.S_ISDIR(st.st_mode):
                return f"{target} {DIRECTORY_TARGET_ERROR}"
            if not stat.S_ISREG(st.st_mode):
                return f"Cannot write '{path}': not a regular file (FIFO, socket, or device)."
            mode = stat.S_IMODE(st.st_mode)
            if st.st_uid != os.geteuid():  # windows-footgun: ok (this writer runs on POSIX only)
                mode |= stat.S_IWUSR  # the replacement is this user's own, and they never marked it read-only
        if refusal := write_refusal(target):
            return refusal
        tmp = os.path.join(parent, f".hermes-tmp.{secrets.token_hex(6)}")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0),
                     0o666 if mode is None else 0o600)
    except OSError as e:
        return f"{e.strerror or e}: {e.filename or target}"
    try:
        if mode is not None:
            try:
                os.fchmod(fd, mode)  # before any content: the bytes never sit in a wider file
            except OSError:
                pass  # best effort, as in the shell script (the temp then stays 0o600)
        with open(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp, target)
    except OSError as e:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        return f"{e.strerror or e}: {e.filename or target}"
    return None


def check_regular_target(path: str) -> Optional[str]:
    """Classify a local target without blocking on FIFOs: ``"missing"``, ``"not_regular"``, or ``None``."""
    try:
        fd = _open_regular(path)
    except _NotRegular:
        return "not_regular"
    except OSError:
        return None
    if fd is None:
        return "not_regular" if os.path.islink(path) else "missing"
    os.close(fd)
    return None


def sha256_of(path: str) -> Optional[str]:
    """Hex sha256 of the regular file at ``path``; None when it cannot be read natively."""
    try:
        fd = _open_regular(path)
        if fd is None:
            return None
        digest = hashlib.sha256()
        with open(fd, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                digest.update(chunk)
    except OSError:
        return None
    return digest.hexdigest()


def parent_dir(path: str) -> str:
    """Parent directory of *path*, handling Windows drive paths on POSIX controllers."""
    if re.match(r"^[A-Za-z]:[\\/]", path):
        return ntpath.dirname(path) or "."
    return os.path.dirname(path) or "."


def read_probe_shell_script(
    arg: str,
    offset: int,
    end_line: int,
    line_clamp_bytes: int,
    sentinel: str,
    *,
    unreadable_sentinel: str,
    directory_sentinel: str,
    not_regular_sentinel: str,
    missing_sentinel: str,
) -> str:
    """One compound shell command answering every question ``read_file`` asks."""
    mark = f"echo {sentinel}"
    return (
        f"if [ -f {arg} ]; then "
        f"if [ ! -r {arg} ]; then echo {unreadable_sentinel}; else "
        f"wc -c < {arg} 2>/dev/null; {mark}; "
        f"{{ head -c 1000 | base64; }} 2>/dev/null < {arg}; __hs=$?; {mark}; "
        f"{{ sed -n '{offset},{end_line}p' | cut -b1-{line_clamp_bytes}; }} 2>/dev/null < {arg}; __hr=$?; {mark}; "
        f"wc -l < {arg} 2>/dev/null; {mark}; "
        f"tail -c 1 -- {arg} 2>/dev/null | wc -l; {mark}; "
        f'echo "$__hs $__hr"; fi; '
        f"elif [ -d {arg} ]; then echo {directory_sentinel}; "
        f"elif [ -e {arg} ] || [ -L {arg} ]; then echo {not_regular_sentinel}; "
        f"else echo {missing_sentinel}; fi"
    )


def write_probe_shell_script(
    arg: str,
    sentinel: str,
    body: Optional[str],
    *,
    missing_sentinel: str,
) -> str:
    """One compound shell command for the on-disk questions ``write_file`` asks."""
    if body == "cat":
        body_cmd = f"cat -- {arg} 2>/dev/null"
    elif body == "sample":
        body_cmd = f"head -c 4096 -- {arg} 2>/dev/null"
    else:
        body_cmd = ":"
    return (
        f"if [ -f {arg} ]; then "
        f"head -c 4 -- {arg} 2>/dev/null | base64 2>/dev/null; echo {sentinel}; "
        f"{body_cmd}; "
        f"else echo {missing_sentinel}; fi"
    )


def sha256_shell_script(quoted_path: str) -> str:
    """Portable shell command printing the sha256 digest of ``quoted_path`` via stdin."""
    return (
        "(if command -v sha256sum >/dev/null 2>&1; then sha256sum; "
        f"else shasum -a 256; fi) 2>/dev/null < {quoted_path}"
    )


def parse_sha256_output(output: str) -> Optional[str]:
    """Extract a lowercase 64-hex sha256 digest from the first whitespace token of *output*."""
    tokens = output.split()
    if tokens and re.fullmatch(r"[0-9a-fA-F]{64}", tokens[0]):
        return tokens[0].lower()
    return None


def parse_fenced_sha256(output: str, sentinel: str) -> Optional[str]:
    """Extract a post-write sha256 emitted after ``sentinel`` on its own line."""
    marker = sentinel + "\n"
    idx = output.rfind(marker)
    if idx < 0:
        return None
    tail = _strip_terminal_fence_leaks(output[idx + len(marker):])
    return parse_sha256_output(tail)


def probe_regular_file_native(path: str) -> Optional[tuple[int, str]]:
    """Classify a local POSIX path without blocking on FIFOs.

    Returns ``(file_size, status)`` matching ``_probe_regular_file`` (``"ok"``,
    ``"missing"``, ``"not_regular"``, ``"unreadable"``), or ``None`` to fall back
    to the shell probe on unexpected OS errors.
    """
    try:
        st = os.stat(path)
    except (FileNotFoundError, NotADirectoryError):
        return (0, "not_regular") if os.path.islink(path) else (0, "missing")
    except PermissionError:
        return None
    except OSError:
        return (0, "not_regular") if os.path.islink(path) else None
    if not stat.S_ISREG(st.st_mode):
        return 0, "not_regular"
    # Use os.access rather than os.open()+os.close(): closing any fd to an open
    # inode in this process drops all POSIX fcntl locks held on it (e.g. live
    # SQLite databases).
    if not os.access(path, os.R_OK):
        return 0, "unreadable"
    return st.st_size, "ok"


def read_file_raw_native(
    path: str,
    max_bytes: int,
    *,
    is_image_fn: Callable[[str], bool],
    has_binary_ext_fn: Callable[[str], bool],
    is_binary_bytes_fn: Callable[[bytes], bool],
) -> tuple[str, dict]:
    """Read a local POSIX regular file natively for ``read_file_raw``.

    Single ``O_RDONLY | O_NONBLOCK`` open + ``fstat`` avoids stat-then-open races
    and never blocks on FIFOs. Returns ``(status, payload)`` where ``status`` is
    one of ``"ok"``, ``"missing"``, ``"not_regular"``, ``"unreadable"``,
    ``"image"``, ``"binary"``, ``"too_large"``, or ``"fallback"``.
    """
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    except (FileNotFoundError, NotADirectoryError):
        return ("not_regular", {}) if os.path.islink(path) else ("missing", {})
    except PermissionError:
        try:
            st = os.stat(path)
        except OSError:
            return "fallback", {}
        return ("unreadable", {}) if stat.S_ISREG(st.st_mode) else ("not_regular", {})
    except OSError:
        if os.path.islink(path):
            return "not_regular", {}
        return "fallback", {}

    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            return "not_regular", {}
        file_size = st.st_size
        if is_image_fn(path):
            return "image", {"file_size": file_size}
        with open(fd, "rb", closefd=False) as fh:
            sample = fh.read(1000)
            if has_binary_ext_fn(path) or is_binary_bytes_fn(sample):
                return "binary", {"file_size": file_size, "sample": sample}
            if file_size > max_bytes:
                return "too_large", {"file_size": file_size}
            remaining = max_bytes - len(sample)
            rest = fh.read(remaining + 1) if remaining >= 0 else b""
            data = sample + rest
            if len(data) > max_bytes:
                return "too_large", {"file_size": len(data)}
            effective_size = len(data) if file_size == 0 and data else file_size
            return "ok", {"data": data, "file_size": effective_size}
    except PermissionError:
        return "unreadable", {}
    except OSError:
        return "fallback", {}
    finally:
        os.close(fd)


def list_dir_entries_native(dir_path: str, *, limit_head: bool = False) -> Optional[list[str]]:
    """Sorted entry names from ``os.listdir`` on local POSIX; None on OSError."""
    try:
        entries = sorted(os.listdir(dir_path))
    except OSError:
        return None
    return entries[:50] if limit_head else entries


def find_unicode_variant_match(path: str, entries: list[str]) -> Optional[str]:
    """Unique unicode-equivalent entry name in ``entries`` for ``path``, or None."""
    dir_path = os.path.dirname(path) or "."
    filename = os.path.basename(path)
    if not filename or not entries:
        return None
    target = filename_match_key(filename)
    candidates = [
        entry for entry in entries
        if entry and entry != filename and filename_match_key(entry) == target
    ]
    if len(candidates) == 1:
        return os.path.join(dir_path, candidates[0]) if dir_path != "." or "/" in path else candidates[0]
    return None


def rank_similar_files(dir_path: str, filename: str, entries: list[str], *, limit: int = 5) -> list[str]:
    """Up to ``limit`` similar filenames from the first 50 entries in ``dir_path``."""
    basename_no_ext = os.path.splitext(filename)[0].lower()
    ext = os.path.splitext(filename)[1].lower()
    lower_name = filename.lower()
    scored: list[tuple[int, str]] = []
    for f in entries[:50]:
        if not f:
            continue
        lf = f.lower()
        score = 0
        if lf == lower_name:
            score = 100
        elif os.path.splitext(f)[0].lower() == basename_no_ext:
            score = 90
        elif lf.startswith(lower_name) or lower_name.startswith(lf):
            score = 70
        elif lower_name in lf:
            score = 60
        elif lf in lower_name and len(lf) > 2:
            score = 40
        elif ext and os.path.splitext(f)[1].lower() == ext:
            common = set(lower_name) & set(lf)
            if len(common) >= max(len(lower_name), len(lf)) * 0.4:
                score = 30
        if score == 0 and difflib.SequenceMatcher(None, lower_name, lf).ratio() >= 0.8:
            score = 50
        if score > 0:
            scored.append((score, os.path.join(dir_path, f)))
    scored.sort(key=lambda x: -x[0])
    return [fp for _, fp in scored[:limit]]


def scan_page_stream(
    chunks: Iterable[tuple[bool, bytes]],
    offset: int,
    limit: int,
    clamp: int,
) -> tuple[list[bytes], int, int, int, int, bytes, bytes]:
    """Scan ``(prefix, chunk)`` pairs once: collect clamped page lines, line count, and sha256."""
    end_line = offset + limit - 1
    page: list[bytes] = []
    total_lines = 0
    lineno = 1              # the line currently being scanned
    kept = bytearray()      # first ``clamp`` bytes of that line
    have_partial = False    # that line has bytes but no newline yet
    last_byte = b""
    bytes_read = 0
    digest = hashlib.sha256()
    for prefix, chunk in chunks:
        bytes_read += len(chunk)
        digest.update(chunk)
        last_byte = chunk[-1:]
        if prefix:
            total_lines += chunk.count(b"\n")
            lineno = total_lines + 1
            offset, end_line = lineno, lineno + limit - 1
            continue
        pos, n = 0, len(chunk)
        if cnt := skip_dense_prefix(chunk, offset - lineno):
            total_lines += cnt
            lineno += cnt
            have_partial = not chunk.endswith(b"\n")
            continue
        while pos < n:
            if lineno > end_line:
                # Count the unread suffix in bulk, including the chunk
                # where the page ends. The digest still covers every byte.
                total_lines += chunk.count(b"\n", pos)
                break
            nl = chunk.find(b"\n", pos)
            in_page = offset <= lineno
            if nl < 0:
                if in_page and len(kept) < clamp:
                    kept += chunk[pos:pos + (clamp - len(kept))]
                have_partial = True
                break
            if in_page:
                if len(kept) < clamp:
                    kept += chunk[pos:min(nl, pos + (clamp - len(kept)))]
                page.append(bytes(kept) + b"\n")
            kept = bytearray()
            have_partial = False
            total_lines += 1
            lineno += 1
            pos = nl + 1
    if have_partial and offset <= lineno <= end_line:
        # ``sed`` prints a final line that lacks a newline; ``cut`` adds one.
        page.append(bytes(kept) + b"\n")
    return page, offset, end_line, total_lines, bytes_read, last_byte, digest.digest()


__all__ = [
    "DIRECTORY_TARGET_ERROR",
    "READ_ONLY_SHELL_CHECK",
    "READ_ONLY_TARGET_ERROR",
    "atomic_write",
    "atomic_write_shell_script",
    "check_regular_target",
    "entry_path",
    "find_unicode_variant_match",
    "is_read_only",
    "list_dir_entries_native",
    "move_source_refusal",
    "parent_dir",
    "parse_fenced_sha256",
    "parse_sha256_output",
    "probe",
    "probe_regular_file_native",
    "rank_similar_files",
    "read_capped",
    "read_file_raw_native",
    "read_probe_shell_script",
    "scan_page_stream",
    "sha256_of",
    "sha256_shell_script",
    "uses_changed_link",
    "write_probe_shell_script",
    "write_refusal",
]
