"""Round 2 hardening regression tests for built-in file tools and path safety.

Exercises real files, real symlinks, real chmod 000 permissions, real /proc/version,
real bash execution of shell scripts/commands, real sha256sum, and real concurrent
threads on FileLedger. Transport stubs are used ONLY where testing remote/Windows
command generation on a POSIX controller.
"""

from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from tools.builtin.files import (
    guards,
    models,
    native,
    state as file_state,
    tool as file_tools,
    tracking,
)
from tools.builtin.files.models import SearchMatch, SearchResult
from tools.builtin.files.operations import (
    ShellFileOperations,
    UNREADABLE_SENTINEL,
)
from utils.path_safety import has_traversal_component


@pytest.fixture(autouse=True)
def _avoid_live_manifest_in_subprocess_guard(monkeypatch):
    """This checkout lives under ~/.hermes, so live_system_guard's subprocess
    check triggers home_io_guard when reading /home/claw/.hermes/manifest.json."""
    monkeypatch.setattr("gateway.status.cli_launcher_names", lambda: frozenset({"hermes"}))


def _j(raw: str) -> dict:
    return json.loads(raw)


class _BashEnv:
    """Minimal real-bash terminal env that bypasses PM manifest lookups."""

    uses_host_filesystem = True
    is_local = True

    def __init__(self, cwd: str) -> None:
        self.cwd = cwd

    def execute(
        self,
        command: str,
        cwd: str | None = None,
        timeout: int | None = None,
        stdin_data: str | None = None,
    ) -> dict:
        proc = subprocess.run(
            ["bash", "-c", command],
            cwd=cwd or self.cwd,
            input=stdin_data,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout or 15,
            check=False,
        )
        return {"output": proc.stdout, "returncode": proc.returncode}


class _CapturingEnv:
    """Stub transport solely for inspecting generated remote/Windows commands."""

    uses_host_filesystem = False
    is_local = False

    def __init__(
        self,
        cwd: str = "/remote",
        *,
        uses_windows_native_paths: bool = False,
        handler=None,
    ) -> None:
        self.cwd = cwd
        self.uses_windows_native_paths = uses_windows_native_paths
        self.commands: list[str] = []
        self._handler = handler

    def execute(self, command: str, cwd: str | None = None, **kwargs) -> dict:
        self.commands.append(command)
        if self._handler is not None:
            return self._handler(command, cwd=cwd, **kwargs)
        return {"output": "", "returncode": 0}


@pytest.fixture
def isolated_local(tmp_path: Path, monkeypatch):
    hermes_home = tmp_path / ".hermes"
    hermes_home.mkdir(exist_ok=True)
    tok = set_hermes_home_override(str(hermes_home))
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    ops = ShellFileOperations(_BashEnv(str(tmp_path)), cwd=str(tmp_path))
    monkeypatch.setattr(file_tools, "_get_file_ops", lambda task_id="default": ops)
    ledger = file_state.FileLedger()
    try:
        with file_state.use_ledger(ledger):
            yield tmp_path, hermes_home, ops, ledger
    finally:
        reset_hermes_home_override(tok)


def _decode_python_snippet(cmd: str) -> str:
    m = re.search(r"base64\.b64decode\('([A-Za-z0-9+/=]+)'\)", cmd)
    assert m, f"expected base64-encoded python snippet in: {cmd}"
    return base64.b64decode(m.group(1)).decode("utf-8")


# ---------------------------------------------------------------------------
# 1. patch_tool no_change=True must not touch FileLedger / stale markers
# ---------------------------------------------------------------------------


def test_patch_tool_no_change_does_not_promote_unread_file_or_block_sibling(isolated_local, monkeypatch):
    tmp_path, _home, _ops, ledger = isolated_local
    target = tmp_path / "already.py"
    target.write_text("value = 'new'\n", encoding="utf-8")
    resolved = str(target.resolve())

    stale_calls: list = []
    monkeypatch.setattr(
        file_tools,
        "_mark_verification_stale",
        lambda *a, **kw: stale_calls.append((a, kw)),
    )

    # Real already-applied replace returns success=True, no_change=True.
    res = _j(
        file_tools.patch_tool(
            path=str(target),
            old_string="value = 'old'",
            new_string="value = 'new'",
            task_id="task-a",
        )
    )
    assert res["success"] is True
    assert res["no_change"] is True
    assert "files_modified" not in res
    assert stale_calls == []
    assert ledger.view_of("task-a", resolved) is None

    # Sibling subagent must NOT be blocked by a SIBLING_WROTE claim from a no-op.
    snap = tracking._file_version(resolved)
    assert snap is not None
    cur_ver = file_state.version_from_snapshot(snap)
    ledger.saw("sibling", resolved, cur_ver, complete=True)
    assert ledger.decide("sibling", resolved, cur_ver, whole_file=True) is None


# ---------------------------------------------------------------------------
# 2. V4A Delete symlink & Move unread file ledger invariants
# ---------------------------------------------------------------------------


@pytest.mark.platforms("posix")
def test_v4a_delete_symlink_does_not_mark_target_complete_and_invalidates_entry(isolated_local):
    tmp_path, _home, _ops, ledger = isolated_local
    real_target = tmp_path / "real.txt"
    real_target.write_text("secret target\n", encoding="utf-8")
    link = tmp_path / "link.txt"
    link.symlink_to(real_target)

    resolved_target = str(real_target.resolve())
    entry_link = str(link)

    # Seed a stale entry view for the symlink path itself.
    ledger.saw("task-del", entry_link, file_state.Version("1:1:1:1:1:" + "a" * 64), complete=True)
    assert ledger.view_of("task-del", resolved_target) is None

    patch_text = f"*** Begin Patch\n*** Delete File: {link}\n*** End Patch\n"
    res = _j(file_tools.patch_tool(patch=patch_text, task_id="task-del"))
    assert res.get("success") is True, res
    assert not os.path.lexists(link)
    assert real_target.exists()
    assert real_target.read_text(encoding="utf-8") == "secret target\n"
    assert ledger.view_of("task-del", entry_link) is None
    assert ledger.view_of("task-del", resolved_target) is None


@pytest.mark.platforms("posix")
def test_v4a_move_unread_and_partial_file_never_marks_dst_complete(isolated_local):
    tmp_path, _home, _ops, ledger = isolated_local
    src = tmp_path / "unread.txt"
    dst = tmp_path / "moved.txt"
    src.write_text("line1\nline2\n", encoding="utf-8")
    src_resolved = str(src.resolve())
    dst_resolved = str(dst.resolve())

    # Unread source move.
    res = _j(
        file_tools.patch_tool(
            patch=f"*** Begin Patch\n*** Move File: {src} -> {dst}\n*** End Patch\n",
            task_id="task-mv",
        )
    )
    assert res.get("success") is True, res
    assert not src.exists() and dst.exists()
    assert ledger.view_of("task-mv", src_resolved) is None
    assert ledger.view_of("task-mv", dst_resolved) is None

    # Partial source move -> dst must NOT become complete=True.
    src2 = tmp_path / "partial.txt"
    dst2 = tmp_path / "partial_moved.txt"
    src2.write_text("a\nb\n", encoding="utf-8")
    snap = tracking._file_version(str(src2.resolve()))
    assert snap is not None
    ledger.saw("task-mv", str(src2.resolve()), file_state.version_from_snapshot(snap), complete=False)

    res2 = _j(
        file_tools.patch_tool(
            patch=f"*** Begin Patch\n*** Move File: {src2} -> {dst2}\n*** End Patch\n",
            task_id="task-mv",
        )
    )
    assert res2.get("success") is True, res2
    assert ledger.view_of("task-mv", str(src2.resolve())) is None
    dst2_view = ledger.view_of("task-mv", str(dst2.resolve()))
    assert dst2_view is None or dst2_view.complete is False


# ---------------------------------------------------------------------------
# 3. _filter_read_blocked_search_results total_count adjustment
# ---------------------------------------------------------------------------


def test_filter_read_blocked_search_results_adjusts_untruncated_total_count(isolated_local):
    tmp_path, hermes_home, _ops, _ledger = isolated_local
    auth = hermes_home / "auth.json"
    auth.write_text('{"tok": "secret"}', encoding="utf-8")
    safe = tmp_path / "notes.txt"
    safe.write_text("hello", encoding="utf-8")

    # Untruncated count mode: blocked file's count (7) subtracted from total_count (10) -> 3.
    r_counts = SearchResult(
        counts={str(auth): 7, str(safe): 3},
        total_count=10,
        truncated=False,
    )
    omitted = file_tools._filter_read_blocked_search_results(r_counts, "t-cnt")
    assert omitted == 1
    assert r_counts.counts == {str(safe): 3}
    assert r_counts.total_count == 3

    # Untruncated matches + files: no double-subtraction.
    r_mf = SearchResult(
        matches=[
            SearchMatch(path=str(auth), line_number=1, content="secret"),
            SearchMatch(path=str(safe), line_number=1, content="ok"),
        ],
        files=[str(auth), str(safe)],
        total_count=2,
        truncated=False,
    )
    omitted_mf = file_tools._filter_read_blocked_search_results(r_mf, "t-mf")
    assert omitted_mf == 2
    assert r_mf.total_count == 1

    # Truncated result preserves lower-bound total_count (matches existing contract).
    r_trunc = SearchResult(
        matches=[SearchMatch(path=str(auth), line_number=1, content="x")],
        total_count=5,
        truncated=True,
    )
    file_tools._filter_read_blocked_search_results(r_trunc, "t-tr")
    assert r_trunc.total_count == 5


# ---------------------------------------------------------------------------
# 4. guards.py binary document symlink bypass & _target_regular_file_state
# ---------------------------------------------------------------------------


@pytest.mark.platforms("posix")
def test_check_binary_document_write_blocks_symlinks_to_doc_sidecar_pdf_db(isolated_local):
    tmp_path, _home, _ops, _ledger = isolated_local

    # Opaque document symlink (.docx)
    docx = tmp_path / "report.docx"
    docx.write_bytes(b"PK\x03\x04fake")
    link_docx = tmp_path / "edit_me.txt"
    link_docx.symlink_to(docx)
    assert guards._check_binary_document_write(str(link_docx), "tbin") is not None

    # SQLite sidecar symlink (-wal), even when dangling
    link_wal = tmp_path / "sidecar.txt"
    link_wal.symlink_to(tmp_path / "app.db-wal")
    assert guards._check_binary_document_write(str(link_wal), "tbin") is not None

    # Existing PDF symlink
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")
    link_pdf = tmp_path / "pdf_alias.txt"
    link_pdf.symlink_to(pdf)
    err_pdf = guards._check_binary_document_write(str(link_pdf), "tbin")
    assert err_pdf is not None and "PDF" in err_pdf

    # Existing .db symlink
    db = tmp_path / "store.db"
    db.write_bytes(b"SQLite format 3\x00")
    link_db = tmp_path / "db_alias.txt"
    link_db.symlink_to(db)
    assert guards._check_binary_document_write(str(link_db), "tbin") is not None

    # Creating a brand-new .pdf stays allowed
    new_pdf = tmp_path / "brand_new.pdf"
    assert guards._check_binary_document_write(str(new_pdf), "tbin") is None


@pytest.mark.platforms("posix")
def test_target_regular_file_state_absent_vs_unavailable(isolated_local):
    tmp_path, _home, _ops, _ledger = isolated_local

    # Absent regular path
    assert guards._target_regular_file_state(str(tmp_path / "nope.pdf"), "tst") == "absent"

    # NotADirectoryError -> absent
    plain = tmp_path / "file.txt"
    plain.write_text("x", encoding="utf-8")
    assert guards._target_regular_file_state(str(plain / "child.pdf"), "tst") == "absent"

    # Symlink loop (ELOOP) -> unavailable, and binary guard fails closed
    loop = tmp_path / "loop.pdf"
    loop.symlink_to(loop)
    assert guards._target_regular_file_state(str(loop), "tst") == "unavailable"
    err = guards._check_binary_document_write(str(loop), "tst")
    assert err is not None and "could not establish" in err

    # EACCES on parent dir -> unavailable (non-root only)
    if os.geteuid() != 0:
        locked = tmp_path / "locked_dir"
        locked.mkdir()
        secret_db = locked / "secret.db"
        secret_db.write_bytes(b"SQLite format 3\x00")
        os.chmod(locked, 0)
        try:
            assert guards._target_regular_file_state(str(secret_db), "tst") == "unavailable"
            assert guards._check_binary_document_write(str(secret_db), "tst") is not None
        finally:
            os.chmod(locked, 0o700)


# ---------------------------------------------------------------------------
# 5. Remote backend host-FS bleed (guards.py, tool.py, tracking.py)
# ---------------------------------------------------------------------------


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("env_type", ["ssh", "docker", "modal"])
def test_remote_backends_never_expand_host_tilde_or_follow_host_symlinks(
    tmp_path: Path, monkeypatch, env_type: str
):
    hermes_home = tmp_path / "host_home" / ".hermes"
    hermes_home.mkdir(parents=True)
    host_cfg = hermes_home / "config.yaml"
    host_cfg.write_text("approvals:\n  mode: manual\n", encoding="utf-8")
    tok = set_hermes_home_override(str(hermes_home))
    try:
        monkeypatch.setenv("TERMINAL_ENV", env_type)
        monkeypatch.setattr(guards, "_terminal_env_type_for_task", lambda task_id="default": env_type)
        monkeypatch.setattr(
            "terminal_backends.workspace_paths._terminal_env_type_for_task",
            lambda task_id="default": env_type,
        )
        # Host symlink pointing to AGENTS.md and /dev/zero
        host_agents = tmp_path / "AGENTS.md"
        host_agents.write_text("instructions", encoding="utf-8")
        sym_agents = tmp_path / "harmless_note.txt"
        sym_agents.symlink_to(host_agents)
        sym_zero = tmp_path / "zero_alias"
        sym_zero.symlink_to("/dev/zero")

        # 1. _protected_instruction_reason must use lexical normalization (never follow host symlink)
        assert guards._protected_instruction_reason(str(sym_agents), "rem", enabled=True, extra_patterns=[]) is None

        # 2. _check_sensitive_path must not expand controller-host ~
        with patch("hermes_constants.get_subprocess_home", return_value=str(tmp_path / "host_home")):
            assert guards._check_sensitive_path("~/.hermes/config.yaml", "rem") is None

        # 3. _is_blocked_device must not follow host symlink or expand host ~
        assert file_tools._is_blocked_device(str(sym_zero), task_id="rem") is False
        assert file_tools._is_blocked_device("/dev/zero", task_id="rem") is True
        with patch("tools.builtin.files.tool._expand_tilde", side_effect=AssertionError("host ~ expanded")):
            assert file_tools._is_blocked_device("~/data.txt", task_id="rem") is False

        # 4. tracking._on_host / _file_metadata / _file_version return False / None
        assert tracking._on_host(str(host_agents), "rem") is False
        assert tracking._file_metadata(str(host_agents), "rem") is None
        assert tracking._file_version(str(host_agents), "rem") is None
    finally:
        reset_hermes_home_override(tok)


# ---------------------------------------------------------------------------
# 6. operations.py (MSYS, read_file_bytes, chmod 000, /proc/version, fence,
#    _verify_written_hash, -- terminator, Windows _atomic_write parent dir)
# ---------------------------------------------------------------------------


def test_windows_msys_paths_translated_in_python_snippets():
    env = _CapturingEnv(cwd="/c/work", uses_windows_native_paths=True)
    ops = ShellFileOperations(env, cwd="/c/work")

    ops.delete_file("/c/Users/alice/tmp.txt")
    del_code = _decode_python_snippet(env.commands[-1])
    assert r"C:\Users\alice\tmp.txt" in del_code or "C:\\\\Users\\\\alice\\\\tmp.txt" in del_code

    env.commands.clear()
    ops.list_directory("/c/Users/alice/docs", structured=True)
    ls_code = _decode_python_snippet(env.commands[0])
    assert "C:\\\\Users\\\\alice\\\\docs" in ls_code

    env.commands.clear()
    ops._try_read_utf16("/c/Users/alice/note.txt", 1, 10, 100)
    u16_code = _decode_python_snippet(env.commands[0])
    assert "C:\\\\Users\\\\alice\\\\note.txt" in u16_code


def test_read_file_bytes_fenced_capped_chunked_and_size_verified():
    payload = b"hello world 0123456789"
    first_chunk = payload[:8]
    chunks_called: list[tuple] = []

    class _ChunkedEnv(_CapturingEnv):
        exact_read_chunk_bytes = 8

        def fetch_file_chunks(self, path: str, total: int, first: bytes) -> bytes:
            chunks_called.append((path, total, first))
            return payload

    def handler(cmd: str, **kwargs) -> dict:
        if "if [ -f" in cmd:
            return {"output": f"{len(payload)}\n", "returncode": 0}
        m = re.search(r"echo (__HERMES_RB_[0-9a-f]+__)", cmd)
        assert m, f"read_file_bytes must use fenced_read: {cmd}"
        assert "head -c" in cmd
        sentinel = m.group(1)
        b64 = base64.b64encode(first_chunk).decode("ascii")
        return {
            "output": f"NOISE\n{sentinel}\n{b64}\n{sentinel}\n{len(payload)}\n{sentinel}\n0\n",
            "returncode": 0,
        }

    env = _ChunkedEnv(handler=handler)
    ops = ShellFileOperations(env)
    res = ops.read_file_bytes("/remote/big.bin", max_bytes=1024)
    assert not res.error, res.error
    assert base64.b64decode(res.base64_content) == payload
    assert chunks_called == [("/remote/big.bin", len(payload), first_chunk)]

    # Garbled / mismatched wc -c must fail closed.
    def bad_handler(cmd: str, **kwargs) -> dict:
        if "if [ -f" in cmd:
            return {"output": "10\n", "returncode": 0}
        sentinel = re.search(r"echo (__HERMES_RB_[0-9a-f]+__)", cmd).group(1)
        b64 = base64.b64encode(b"NOPE").decode("ascii")
        return {
            "output": f"{sentinel}\n{b64}\n{sentinel}\n10\n{sentinel}\n0\n",
            "returncode": 0,
        }

    bad_ops = ShellFileOperations(_CapturingEnv(handler=bad_handler))
    bad_res = bad_ops.read_file_bytes("/remote/bad.bin", max_bytes=1024)
    assert bad_res.error and "garbled" in bad_res.error


@pytest.mark.platforms("posix")
def test_chmod_000_returns_permission_error_not_empty_file(tmp_path: Path):
    if os.geteuid() == 0:
        pytest.skip("root bypasses chmod 000 permission checks")
    secret = tmp_path / "locked.txt"
    secret.write_text("do not claim empty\n", encoding="utf-8")
    os.chmod(secret, 0)
    try:
        env = _BashEnv(str(tmp_path))
        ops = ShellFileOperations(env, cwd=str(tmp_path))

        # Compound probe path (non-native).
        with patch.object(ops, "_native_read_enabled", return_value=False):
            r_compound = ops.read_file(str(secret))
        assert r_compound.error and "empty" not in (r_compound.hint or "").lower()
        assert "permission" in r_compound.error.lower() or "read" in r_compound.error.lower()

        # Sequential probe path.
        r_seq = ops._read_file_sequential(str(secret), 1, 20)
        assert r_seq.error and "empty" not in (r_seq.hint or "").lower()
        assert "permission" in r_seq.error.lower() or "failed to read" in r_seq.error.lower()

        # Native path falls back to sequential and reports permission error.
        r_nat = ops.read_file(str(secret))
        assert r_nat.error and "empty" not in (r_nat.hint or "").lower()

        # Also confirm _read_probe_cmd explicitly checks -r.
        cmd = ops._read_probe_cmd(str(secret), 1, 10, 4096, "__S__")
        assert UNREADABLE_SENTINEL in cmd and "[ ! -r" in cmd
    finally:
        os.chmod(secret, 0o600)


@pytest.mark.platforms("linux")
def test_read_file_native_reads_proc_version_and_preserves_fence_sequences(tmp_path: Path):
    ops = ShellFileOperations(_BashEnv(str(tmp_path)), cwd=str(tmp_path))

    # Real /proc/version reports st_size == 0 but has real text.
    assert os.stat("/proc/version").st_size == 0
    proc_res = ops._read_file_native("/proc/version", 1, 50)
    assert not proc_res.error, proc_res.error
    assert "Linux" in proc_res.content
    assert proc_res.file_size > 0
    assert proc_res.hint != "File is empty (0 bytes)."

    # Real file containing literal fence marker, BEL, and OSC sequence must stay intact.
    tricky = tmp_path / "fences.txt"
    payload = "alpha __HERMES_FENCE_abc123__ end\n\x1b]0;win-title\x07kept\n\x07bell\n"
    tricky.write_bytes(payload.encode("utf-8"))
    res = ops._read_file_native(str(tricky), 1, 20)
    assert not res.error
    assert "__HERMES_FENCE_abc123__" in res.content
    assert "\x1b]0;win-title\x07kept" in res.content
    assert "\x07bell" in res.content


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("filename", ["-dash.txt", "back\\slash.txt", "new\nline.txt"])
def test_verify_written_hash_handles_special_filenames_via_real_bash(tmp_path: Path, filename: str):
    target = tmp_path / filename
    data = b"verified content\n"
    target.write_bytes(data)

    ops = ShellFileOperations(_BashEnv(str(tmp_path)), cwd=str(tmp_path))
    with patch.object(ops, "_native_read_enabled", return_value=False):
        ok, err = ops._verify_written_hash(str(target), data)
        assert ok is True and err is None

        bad_ok, bad_err = ops._verify_written_hash(str(target), b"different\n")
        assert bad_ok is False and bad_err is not None and bad_err.error


@pytest.mark.platforms("posix")
def test_dash_prefixed_filenames_work_across_shell_ops(tmp_path: Path):
    src = tmp_path / "-f"
    dst = tmp_path / "-moved"
    src.write_text("dash line 1\ndash line 2", encoding="utf-8")

    ops = ShellFileOperations(_BashEnv(str(tmp_path)), cwd=str(tmp_path))
    with patch.object(ops, "_native_read_enabled", return_value=False):
        assert ops._cat("-f").stdout == "dash line 1\ndash line 2"
        assert ops._head("-f", 4).stdout == "dash"
        r = ops.read_file("-f")
        assert not r.error and "dash line 1" in r.content
        r_seq = ops._read_file_sequential("-f", 1, 10)
        assert not r_seq.error and "dash line 2" in r_seq.content
        mv_res = ops.move_file("-f", "-moved")
        assert not mv_res.error, mv_res.error
        assert not src.exists() and dst.exists()


def test_atomic_write_windows_parent_dir_on_posix_controller():
    env = _CapturingEnv(cwd="C:\\Users\\alice", uses_windows_native_paths=True)
    ops = ShellFileOperations(env, cwd="C:\\Users\\alice")
    ops._atomic_write(r"C:\Users\alice\sub\note.txt", "hi\n")
    assert env.commands
    assert r"d='C:\Users\alice\sub'" in env.commands[-1]


# ---------------------------------------------------------------------------
# 7. native.py atomic_write_shell_script fail-closed symlink & mktemp
# ---------------------------------------------------------------------------


@pytest.mark.platforms("posix")
def test_atomic_write_shell_script_fails_closed_on_symlink_loop(tmp_path: Path):
    a = tmp_path / "loop_a"
    b = tmp_path / "loop_b"
    a.symlink_to(b)
    b.symlink_to(a)

    script = native.atomic_write_shell_script(
        f"'{tmp_path}'", f"'{a}'", "'.hermes-tmp.XXXXXX'"
    )
    proc = subprocess.run(
        ["bash", "-c", script],
        input="should not overwrite\n",
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "symlink" in proc.stderr.lower()
    assert a.is_symlink() and os.readlink(a) == str(b)


@pytest.mark.platforms("posix")
def test_atomic_write_shell_script_fails_closed_when_mktemp_fails(tmp_path: Path):
    target = tmp_path / "out.txt"
    fake_bin = tmp_path / "fakebin"
    fake_bin.mkdir()
    fake_mktemp = fake_bin / "mktemp"
    fake_mktemp.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    os.chmod(fake_mktemp, 0o755)

    env = dict(os.environ)
    env["PATH"] = f"{fake_bin}:{env.get('PATH', '')}"

    script = native.atomic_write_shell_script(
        f"'{tmp_path}'", f"'{target}'", "'.hermes-tmp.XXXXXX'"
    )
    proc = subprocess.run(
        ["bash", "-c", script],
        input="payload\n",
        text=True,
        env=env,
        capture_output=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "could not create temp file" in proc.stderr.lower()
    assert not target.exists()
    assert not list(tmp_path.glob(".hermes-tmp.*"))


# ---------------------------------------------------------------------------
# 8. utils/path_safety.py has_traversal_component across / and \
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("path_str", "expected"),
    [
        ("..", True),
        ("../etc/passwd", True),
        (r"..\secret", True),
        (r"a\..\b", True),
        (r"C:\foo\..\bar", True),
        (r"a/..\b", True),
        ("a/b/..", True),
        ("..hidden/file", False),
        ("a..b/c", False),
        ("a/.../b", False),
        ("safe/path.txt", False),
        ("", False),
    ],
)
def test_has_traversal_component_cross_platform(path_str: str, expected: bool):
    assert has_traversal_component(path_str) is expected


# ---------------------------------------------------------------------------
# 9. Hardening: models._dir_entry, state.py lock/evict, _get_max_read_chars,
#    tracking._note_read_coverage
# ---------------------------------------------------------------------------


@pytest.mark.platforms("posix")
def test_dir_entry_handles_oserror_on_stat_and_readlink(tmp_path: Path):
    link = tmp_path / "l"
    link.symlink_to(tmp_path / "target")

    def _boom(follow_symlinks=False):
        raise PermissionError("denied")

    fake_entry = SimpleNamespace(name="l", path=str(link), stat=_boom)
    assert models._dir_entry(fake_entry) is None

    with os.scandir(tmp_path) as it:
        entry = next(e for e in it if e.name == "l")
        with patch("os.readlink", side_effect=FileNotFoundError("gone")):
            assert models._dir_entry(entry) is None
        with patch("os.readlink", side_effect=PermissionError("denied")):
            item = models._dir_entry(entry)
            assert item is not None and item["target"] == "?"


def test_file_ledger_lock_safe_under_concurrent_clear():
    ledger = file_state.FileLedger()
    errors: list[BaseException] = []
    entered = threading.Event()
    proceed = threading.Event()

    def holder():
        try:
            with ledger.lock("/tmp/shared_lock_path"):
                entered.set()
                proceed.wait(timeout=5)
        except BaseException as exc:
            errors.append(exc)

    t = threading.Thread(target=holder)
    t.start()
    assert entered.wait(timeout=5)
    ledger.clear()

    # A new lock holder after clear must not have its lock entry dropped by the old holder.
    post_entered = threading.Event()
    post_release = threading.Event()

    def post_holder():
        try:
            with ledger.lock("/tmp/shared_lock_path"):
                post_entered.set()
                post_release.wait(timeout=5)
        except BaseException as exc:
            errors.append(exc)

    t2 = threading.Thread(target=post_holder)
    t2.start()
    assert post_entered.wait(timeout=5)

    proceed.set()
    t.join(timeout=5)
    key = ("", "/tmp/shared_lock_path")
    assert key in ledger._path_locks
    assert ledger._path_lock_users[key] == 1

    post_release.set()
    t2.join(timeout=5)
    assert errors == []
    assert key not in ledger._path_locks


def test_evict_oldest_and_ledger_recency_refresh(monkeypatch):
    d = {"a": 1, "b": 2, "c": 3}
    file_state._evict_oldest(d, 2)
    assert list(d.keys()) == ["b", "c"]

    file_state._evict_oldest(d, 0)
    assert d == {}

    monkeypatch.setattr(file_state, "_MAX_PATHS_PER_AGENT", 2)
    ledger = file_state.FileLedger()
    v = file_state.Version("1:1:1:1:1:" + "0" * 64)
    ledger.saw("t", "/p1", v, complete=True)
    ledger.saw("t", "/p2", v, complete=True)
    # Refresh /p1 — /p2 is now oldest and must be evicted when /p3 arrives.
    ledger.saw("t", "/p1", v, complete=True)
    ledger.saw("t", "/p3", v, complete=True)
    assert ledger.view_of("t", "/p1") is not None
    assert ledger.view_of("t", "/p2") is None
    assert ledger.view_of("t", "/p3") is not None


@pytest.mark.parametrize(
    "bad_val",
    [True, False, float("inf"), float("-inf"), float("nan"), 0.5, 0, -5, "1000", None],
)
def test_get_max_read_chars_rejects_bool_and_non_finite_floats(bad_val):
    with patch("hermes_cli.config.load_config_readonly", return_value={"file_read_max_chars": bad_val}):
        assert file_tools._get_max_read_chars() == file_tools._DEFAULT_MAX_READ_CHARS


def test_get_max_read_chars_accepts_positive_int_and_finite_float():
    with patch("hermes_cli.config.load_config_readonly", return_value={"file_read_max_chars": 2048}):
        assert file_tools._get_max_read_chars() == 2048
    with patch("hermes_cli.config.load_config_readonly", return_value={"file_read_max_chars": 4096.9}):
        assert file_tools._get_max_read_chars() == 4096


def test_note_read_coverage_ignores_inverted_range():
    task_data: dict = {}
    ver = (1, 1, 10, 1, 1, b"\x00" * 32)
    complete, redacted = tracking._note_read_coverage(task_data, "/f", ver, 50, 10, 100, False)
    assert complete is False and redacted is False
    assert task_data["read_coverage"] == {}

    # Existing valid partial range must remain uncorrupted by a later inverted range.
    tracking._note_read_coverage(task_data, "/f", ver, 1, 20, 100, False)
    complete2, _ = tracking._note_read_coverage(task_data, "/f", ver, 200, 100, 100, False)
    assert complete2 is False
    assert task_data["read_coverage"]["/f"]["ranges"] == [(1, 20)]
