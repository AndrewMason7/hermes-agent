"""Tests for file-tool performance optimizations and preserved safety semantics."""

import hashlib
import json
import os
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

import hermes_constants
from terminal_backends.local import LocalEnvironment
from tools.builtin.files import guards, lint as lint_mod, native, operations as ops_mod, tool as file_tool, tracking
from tools.builtin.files.models import SearchMatch, SearchResult, WriteResult
from tools.builtin.files.operations import ShellFileOperations


class _RemoteBashEnv:
    """Fake remote env backed by real bash so inline sha256 scripts really execute."""

    is_local = False
    uses_host_filesystem = False

    def __init__(self, cwd: str, *, strip_sha_line: bool = False, corrupt_sha: str | None = None):
        self.cwd = cwd
        self.commands: list[str] = []
        self._strip_sha_line = strip_sha_line
        self._corrupt_sha = corrupt_sha

    def execute(self, command, cwd=None, timeout=None, stdin_data=None):
        self.commands.append(command)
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
        output = proc.stdout or ""
        if self._strip_sha_line and "sha256sum" in command and "__HERMES_WF_" in output:
            output = ""
        elif self._corrupt_sha is not None and "sha256sum" in command and "__HERMES_WF_" in output:
            head, _sep, _rest = output.rpartition("\n")
            lines = output.splitlines(keepends=True)
            replaced = False
            for idx in range(len(lines) - 1, -1, -1):
                if lines[idx].strip().startswith("__HERMES_WF_"):
                    output = "".join(lines[: idx + 1]) + f"{self._corrupt_sha}  target\n"
                    replaced = True
                    break
            if not replaced:
                output = head
        return {"output": output, "returncode": proc.returncode}


def _isolated_env(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    monkeypatch.setenv("HERMES_NATIVE_FILE_READ", "1")
    file_tool.clear_file_ops_cache()


# ---------------------------------------------------------------------------
# 1. Local >=20KB write_file overwrite spawns 0 subprocesses & native read_file_raw
# ---------------------------------------------------------------------------


@pytest.mark.platforms("posix")
def test_local_large_overwrite_spawns_zero_subprocesses_and_emits_hint(tmp_path: Path, monkeypatch):
    _isolated_env(monkeypatch, tmp_path)
    target = tmp_path / "large.txt"
    old_content = "".join(f"line {i:04d} abcdefghijklmnopqrstuvwxyz\n" for i in range(600))
    assert len(old_content) >= 20_000
    target.write_text(old_content, encoding="utf-8")

    # Seed the ledger with a full read first so stale-write guard allows overwrite.
    read_resp = json.loads(file_tool.read_file_tool(str(target), task_id="perf-t1"))
    assert "error" not in read_resp

    new_content = old_content + "line 9999 added\n"
    ops = file_tool._get_file_ops("perf-t1")
    with patch.object(ops.env, "execute", side_effect=AssertionError("must not spawn shell")) as mocked_exec, \
         patch("subprocess.run", side_effect=AssertionError("no subprocess")):
        raw_resp = json.loads(file_tool.write_file_tool(str(target), new_content, task_id="perf-t1"))

    assert mocked_exec.call_count == 0
    assert raw_resp.get("verified") is True
    assert "error" not in raw_resp
    assert "hint" in raw_resp and "patch" in raw_resp["hint"].lower()
    assert target.read_text(encoding="utf-8") == new_content


@pytest.mark.platforms("posix")
def test_native_read_file_raw_and_probe_preserve_all_semantics(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("HERMES_NATIVE_FILE_READ", "1")
    env = LocalEnvironment(cwd=str(tmp_path))
    ops = ShellFileOperations(env, cwd=str(tmp_path))

    with patch.object(env, "execute", side_effect=AssertionError("native path must not exec")):
        # Regular UTF-8 file + BOM strip + sha256 fidelity
        utf8_file = tmp_path / "note.txt"
        raw_bytes = b"\xef\xbb\xbfhello\nworld\n"
        utf8_file.write_bytes(raw_bytes)
        r = ops.read_file_raw(str(utf8_file))
        assert r.error is None
        assert r.content == "hello\nworld\n"
        assert r.file_size == len(raw_bytes)
        assert r._content_sha256 == hashlib.sha256(raw_bytes).hexdigest()
        assert ops.probe_path_status(str(utf8_file)) == (len(raw_bytes), "ok")

        # Missing file: suggest_similar=False skips ls -1 completely
        missing = tmp_path / "not_here.txt"
        r_no_sim = ops.read_file_raw(str(missing), suggest_similar=False)
        assert r_no_sim.not_found is True and r_no_sim.similar_files == []
        assert ops.probe_path_status(str(missing)) == (0, "missing")

        # Missing file: suggest_similar=True returns nearby names
        (tmp_path / "not_here_2.txt").write_text("x", encoding="utf-8")
        r_sim = ops.read_file_raw(str(missing), suggest_similar=True)
        assert r_sim.not_found is True and any("not_here_2.txt" in s for s in r_sim.similar_files)

        # Directory
        d = tmp_path / "subdir"
        d.mkdir()
        assert "not a regular file" in (ops.read_file_raw(str(d)).error or "").lower()
        assert ops.probe_path_status(str(d)) == (0, "not_regular")

        # FIFO (no writer) must NOT block
        fifo = tmp_path / "pipe.fifo"
        os.mkfifo(fifo)
        assert "not a regular file" in (ops.read_file_raw(str(fifo)).error or "").lower()
        assert ops.probe_path_status(str(fifo)) == (0, "not_regular")

        # Dangling symlink
        dangling = tmp_path / "dangling"
        dangling.symlink_to(tmp_path / "gone")
        assert "not a regular file" in (ops.read_file_raw(str(dangling)).error or "").lower()
        assert ops.probe_path_status(str(dangling)) == (0, "not_regular")

        # Binary file (PNG magic)
        png_bytes = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
        lying_png = tmp_path / "image.txt"
        lying_png.write_bytes(png_bytes)
        r_bin = ops.read_file_raw(str(lying_png))
        assert r_bin.is_binary is True and r_bin.error and "PNG" in r_bin.error

        # UTF-16 parity: read_file_raw treats as binary without spawning shell
        u16 = tmp_path / "utf16.txt"
        u16.write_bytes(b"\xff\xfe" + "Hello\n".encode("utf-16-le"))
        assert ops.read_file_raw(str(u16)).is_binary is True

        # Raw read cap + _too_large
        big = tmp_path / "big.txt"
        big.write_text("a" * 2048, encoding="utf-8")
        monkeypatch.setattr(ops_mod, "_RAW_READ_MAX_BYTES", 64)
        r_big = ops.read_file_raw(str(big))
        assert r_big._too_large is True and "too large" in (r_big.error or "").lower()

        # chmod 000 permission denied (skip under root)
        if os.geteuid() != 0:
            locked = tmp_path / "locked.txt"
            locked.write_text("secret\n", encoding="utf-8")
            os.chmod(locked, 0)
            try:
                r_perm = ops.read_file_raw(str(locked))
                assert r_perm.error and "permission" in r_perm.error.lower()
                assert ops.probe_path_status(str(locked)) == (0, "unreadable")
            finally:
                os.chmod(locked, 0o600)

    # read_file still decodes UTF-16 via its existing helper.
    u16_read = ops.read_file(str(u16))
    assert u16_read.error is None and "Hello" in u16_read.content


# ---------------------------------------------------------------------------
# 2. Remote RTT reductions: write_file (3 -> 2), patch_replace, missing-file ls
# ---------------------------------------------------------------------------


@pytest.mark.platforms("posix")
def test_remote_write_file_uses_two_rtts_and_catches_mismatch(tmp_path: Path):
    target = tmp_path / "remote.txt"

    # Normal remote write: probe + atomic-write-with-inline-sha256 = 2 RTTs, verified=True
    env = _RemoteBashEnv(str(tmp_path))
    ops = ShellFileOperations(env, cwd=str(tmp_path))
    res = ops.write_file(str(target), "alpha\nbeta\n")
    assert res.error is None
    assert res.verified is True
    assert len(env.commands) == 2
    assert target.read_text(encoding="utf-8") == "alpha\nbeta\n"

    # Hash mismatch in inline sha256 MUST fail closed
    bad_env = _RemoteBashEnv(str(tmp_path), corrupt_sha="0" * 64)
    bad_ops = ShellFileOperations(bad_env, cwd=str(tmp_path))
    bad_res = bad_ops.write_file(str(target), "gamma\n")
    assert bad_res.error and "hash differs" in bad_res.error.lower()
    assert len(bad_env.commands) == 2

    # Missing inline sentinel falls back cleanly to 3rd RTT _verify_written_hash
    fb_env = _RemoteBashEnv(str(tmp_path), strip_sha_line=True)
    fb_ops = ShellFileOperations(fb_env, cwd=str(tmp_path))
    fb_res = fb_ops.write_file(str(target), "delta\n")
    assert fb_res.error is None and fb_res.verified is True
    assert len(fb_env.commands) == 3


@pytest.mark.platforms("posix")
def test_remote_patch_replace_skips_redundant_verify_when_write_verified(tmp_path: Path):
    target = tmp_path / "mod.txt"
    target.write_text("hello world\n", encoding="utf-8")

    env = _RemoteBashEnv(str(tmp_path))
    ops = ShellFileOperations(env, cwd=str(tmp_path))
    with patch.object(ops, "_verify_patch_persisted", side_effect=AssertionError("redundant re-read")):
        res = ops.patch_replace(str(target), "world", "hermes")
    assert res.success is True and not res.error
    assert target.read_text(encoding="utf-8") == "hello hermes\n"

    # When write_file does NOT return verified=True, _verify_patch_persisted MUST run.
    ops_unverified = ShellFileOperations(_RemoteBashEnv(str(tmp_path)), cwd=str(tmp_path))
    fake_wr = WriteResult(bytes_written=13, dirs_created=True, verified=None, _content_sha256="a" * 64)
    with patch.object(ops_unverified, "write_file", return_value=fake_wr), \
         patch.object(ops_unverified, "_verify_patch_persisted", return_value=None) as mock_verify:
        res2 = ops_unverified.patch_replace(str(target), "hermes", "world")
    assert res2.success is True
    assert mock_verify.call_count == 1


@pytest.mark.platforms("posix")
def test_remote_read_file_missing_coalesces_ls_to_single_rtt(tmp_path: Path):
    (tmp_path / "config.yaml").write_text("a: 1\n", encoding="utf-8")
    env = _RemoteBashEnv(str(tmp_path))
    ops = ShellFileOperations(env, cwd=str(tmp_path))
    res = ops.read_file(str(tmp_path / "config.yml"))
    assert res.not_found is True
    ls_calls = [c for c in env.commands if c.startswith("ls -1 ")]
    assert len(ls_calls) == 1
    assert any("config.yaml" in s for s in res.similar_files)


# ---------------------------------------------------------------------------
# 3. Lint optimizations: single with_hermes_node_path call + cache, Python lint cache
# ---------------------------------------------------------------------------


@pytest.mark.platforms("posix")
def test_managed_node_linter_calls_with_hermes_node_path_once_and_caches(tmp_path: Path, monkeypatch):
    pm_bin = tmp_path / "pm-bin"
    pm_bin.mkdir()
    fake_node = pm_bin / "node"
    fake_node.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_node.chmod(0o755)
    js_file = tmp_path / "app.js"
    js_file.write_text("const a = 1;\n", encoding="utf-8")

    # Monkeypatched resolver: at most 1 call per lint run (down from 2).
    calls = 0

    def spy_node_path(env):
        nonlocal calls
        calls += 1
        return {**env, "PATH": str(pm_bin)}

    monkeypatch.setattr(hermes_constants, "with_hermes_node_path", spy_node_path)
    ops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)), cwd=str(tmp_path))
    with patch.object(ops.linter, "_lsp_will_handle", return_value=False), \
         patch.object(ops.linter, "_local_workspace_untrusted", return_value=False):
        r = ops.linter.check(str(js_file))
    assert r.success is True
    assert calls == 1

    # Unpatched (real resolver) path caches across repeated calls for same (HERMES_HOME, mtimes).
    monkeypatch.setattr(hermes_constants, "with_hermes_node_path", lint_mod._ORIG_WITH_HERMES_NODE_PATH)
    lint_mod._MANAGED_NODE_CACHE.clear()
    real_calls = 0

    def counting_real(env=None):
        nonlocal real_calls
        real_calls += 1
        return {**(env or {}), "PATH": str(pm_bin)}

    with patch.object(lint_mod, "_ORIG_WITH_HERMES_NODE_PATH", counting_real), \
         patch.object(hermes_constants, "with_hermes_node_path", counting_real):
        ops.linter._resolve_managed_node_tool("node")
        ops.linter._resolve_managed_node_tool("node")
    assert real_calls == 1


def test_python_lint_cache_skips_redundant_compile(tmp_path: Path):
    src = "def ok():\n    return 42\n"
    lint_mod._PYTHON_LINT_CACHE.clear()
    assert lint_mod._lint_python_inproc(src) == (True, "")
    with patch("builtins.compile", side_effect=AssertionError("should hit cache")):
        assert lint_mod._lint_python_inproc(src) == (True, "")

    ops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)), cwd=str(tmp_path))
    py_path = str(tmp_path / "m.py")
    bad = "def broken(:\n"
    res = ops.linter.delta(py_path, pre_content=src, post_content=bad)
    assert not res.success


# ---------------------------------------------------------------------------
# 4. search_tool dedup, readonly config, project_facts cache
# ---------------------------------------------------------------------------


def test_search_tool_deduplicates_read_block_and_secret_checks(tmp_path: Path, monkeypatch):
    _isolated_env(monkeypatch, tmp_path)
    files = [tmp_path / f"f{i}.txt" for i in range(5)]
    for f in files:
        f.write_text("needle\n", encoding="utf-8")
    matches = [SearchMatch(path=str(f), line_number=j + 1, content="needle") for f in files for j in range(10)]
    fake_result = SearchResult(matches=matches, total_count=len(matches))

    ops = file_tool._get_file_ops("search-dedup")
    block_calls: list[str] = []
    secret_calls: list[str] = []
    resolve_calls: list[str] = []

    orig_block = file_tool.get_read_block_error
    orig_secret = file_tool._is_secret_file_arg
    orig_resolve = file_tool._resolved_match_path

    def spy_block(p, **kw):
        block_calls.append(p)
        return orig_block(p, **kw)

    def spy_secret(p):
        secret_calls.append(p)
        return orig_secret(p)

    def spy_resolve(p, tid):
        resolve_calls.append(p)
        return orig_resolve(p, tid)

    with patch.object(ops, "search", return_value=fake_result), \
         patch.object(ops, "hidden_match_counts", return_value={str(f): 10 for f in files}), \
         patch.object(file_tool, "get_read_block_error", side_effect=spy_block), \
         patch.object(file_tool, "_is_secret_file_arg", side_effect=spy_secret), \
         patch.object(file_tool, "_resolved_match_path", side_effect=spy_resolve):
        raw = file_tool.search_tool(pattern="needle", path=str(tmp_path), task_id="search-dedup")

    payload = json.loads(raw)
    assert "error" not in payload
    # 5 unique match files + 1 search root check = 6 max (never 50!).
    assert len(secret_calls) == 5
    assert len(resolve_calls) == 5
    assert len(block_calls) <= 6


def test_tracking_project_facts_cache_hits_and_guards_uses_readonly_config(tmp_path: Path):
    tracking._PROJECT_FACTS_CACHE.clear()
    with patch.object(tracking, "project_facts_for", return_value={"root": str(tmp_path)}) as mock_pf:
        assert tracking._cached_project_facts_for(str(tmp_path)) == {"root": str(tmp_path)}
        assert tracking._cached_project_facts_for(str(tmp_path)) == {"root": str(tmp_path)}
    assert mock_pf.call_count == 1

    with patch("hermes_cli.config.load_config", side_effect=AssertionError("must use load_config_readonly")), \
         patch("hermes_cli.config.load_config_readonly", return_value={}) as mock_ro:
        enabled, extra = guards._protected_instruction_config()
    assert enabled is True and extra == []
    assert mock_ro.call_count == 1


def test_inline_sha_script_format():
    script = native.atomic_write_shell_script("'/d'", "'/d/f'", "'.t.XXXXXX'", hash_sentinel="__S__")
    assert "echo __S__" in script
    assert "sha256sum" in script
    assert "|| true" in script
