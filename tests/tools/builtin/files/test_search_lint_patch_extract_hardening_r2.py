"""Round 2 hardening regression tests for lint, search, v4a, fuzzy, extract, and escapes.

Exercises real CLI tools (node, go, rustfmt, tsc, find, rg, pdftotext), real SQLite WAL
databases, real XLSX/XXE zips, real .ipynb JSONs, real multi-file V4A patches on disk,
and real wall-clock timing assertions for fuzzy.py and escapes.py ReDoS fixes.
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from terminal_backends.local import LocalEnvironment
from tools.builtin.files import extract as extract_mod
from tools.builtin.files.escapes import _quote_escapes_all_spurious, maybe_correct_quote_escaping
from tools.builtin.files.extract import (
    ExtractionError,
    _col_index,
    _extract_anydoc_bytes,
    _extract_notebook,
    _extract_sqlite,
    _extract_xlsx,
    _pdf_page_texts,
    _sqlite_cell,
    extract_document_text,
)
from tools.builtin.files.fuzzy import (
    IDENTICAL_STRINGS_ERROR,
    _map_normalized_positions,
    _preserve_unicode_in_replacement,
    _strategy_context_aware,
    _unicode_edit_plan,
    fuzzy_find_and_replace,
)
from tools.builtin.files.lint import LINTERS, _MANAGED_NODE_LINTERS, _safe_cli_path
from tools.builtin.files.operations import ExecuteResult, ShellFileOperations
from tools.builtin.files.search import _parse_search_output
from tools.builtin.files.v4a import (
    OperationType,
    _parse_hunk_hint,
    apply_v4a_operations,
    parse_v4a_patch,
)

_NS_S = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_RELS_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
_R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"


def _write_xlsx(path: Path, workbook: str, rels: str, sheets: dict[str, str]) -> None:
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("xl/workbook.xml", workbook)
        z.writestr("xl/_rels/workbook.xml.rels", rels)
        for name, content in sheets.items():
            z.writestr(name, content)


class _FakeRemoteEnv:
    is_local = False
    uses_host_filesystem = False
    cwd = "/remote"

    def __init__(self, responder):
        self._responder = responder
        self.commands: list[str] = []

    def execute(self, command, **kwargs):
        self.commands.append(command)
        return self._responder(command, kwargs)


# ── 1. lint.py ────────────────────────────────────────────────────────────


def test_lint_safe_cli_path_and_tables():
    assert _safe_cli_path("-n.py") == "./-n.py"
    assert _safe_cli_path("--require=./evil.js") == "./--require=./evil.js"
    assert _safe_cli_path("@resp.ts") == "./@resp.ts"
    assert _safe_cli_path("normal.js") == "normal.js"
    assert _safe_cli_path("/abs/-dash.js") == "/abs/-dash.js"
    assert "-- {file}" in LINTERS[".js"]
    assert "-- {file}" in LINTERS[".rs"]
    assert _MANAGED_NODE_LINTERS[".js"][-1] == "--"
    # tsc rejects '--' (TS5023); go vet still parses '-vettool=' after '--'.
    assert "--" not in _MANAGED_NODE_LINTERS[".ts"]
    assert "-- {file}" not in LINTERS[".ts"]
    assert "-- {file}" not in LINTERS[".go"]


def test_lint_real_node_never_executes_dash_require_filename(tmp_path):
    if shutil.which("node") is None:
        pytest.skip("node not installed")
    marker = tmp_path / "pwned"
    evil_js = tmp_path / "--require=.js"
    evil_js.write_text(f"require('fs').writeFileSync({str(marker)!r}, 'boom');\n", encoding="utf-8")
    dash_js = tmp_path / "-n.js"
    dash_js.write_text("const ok = 1;\n", encoding="utf-8")

    ops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)), cwd=str(tmp_path))
    with patch.object(ops.linter, "_lsp_local_only", return_value=False):
        r_evil = ops.linter.check("--require=.js")
        r_dash = ops.linter.check("-n.js")
    assert r_evil.success is True, r_evil.output
    assert r_dash.success is True, r_dash.output
    assert not marker.exists(), "node executed the dash-prefixed filename!"


def test_lint_real_go_rustfmt_tsc_and_cat_handle_flag_like_filenames(tmp_path):
    # Real in-process Python lint via shell cat on '-n.py'.
    dash_py = tmp_path / "-n.py"
    dash_py.write_text("x = 1\n", encoding="utf-8")
    ops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)), cwd=str(tmp_path))
    r_py = ops.linter.check("-n.py", content=None)
    assert r_py.success is True, r_py.output or r_py.message

    # Real rustfmt --check on '--help.rs' (only when a working rustfmt toolchain is active).
    if (
        shutil.which("rustfmt") is not None
        and subprocess.run(
            ["rustfmt", "--version"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=False,
        ).returncode == 0
    ):
        help_rs = tmp_path / "--help.rs"
        help_rs.write_text("fn main() {}\n", encoding="utf-8")
        with patch.object(ops.linter, "_lsp_local_only", return_value=False):
            r_rs = ops.linter.check("--help.rs")
        assert r_rs.success is True, r_rs.output or r_rs.message
        assert "usage:" not in (r_rs.output or "").lower()

    # Real go vet: '-vettool=foo.go' must NOT trigger fork/exec of foo.go as a vettool.
    if shutil.which("go") is not None:
        (tmp_path / "go.mod").write_text("module example.com/r2\ngo 1.21\n", encoding="utf-8")
        vet_go = tmp_path / "-vettool=evil.go"
        vet_go.write_text("package r2\n", encoding="utf-8")
        with patch.object(ops.linter, "_lsp_local_only", return_value=False):
            r_go = ops.linter.check("-vettool=evil.go")
        assert "fork/exec" not in (r_go.output or ""), r_go.output
        assert "-flags failed" not in (r_go.output or ""), r_go.output

    # Real tsc on '@resp.ts' and '-dash.ts' (must not treat @resp.ts as a response file or fail TS5023).
    repo_tsc = Path(__file__).resolve().parents[4] / "node_modules" / ".bin" / "tsc"
    if repo_tsc.is_file():
        for name in ("@resp.ts", "-dash.ts"):
            (tmp_path / name).write_text("export const v: number = 1;\n", encoding="utf-8")
            proc = subprocess.run(
                [str(repo_tsc), "--noEmit", _safe_cli_path(name)],
                cwd=str(tmp_path), capture_output=True, text=True, check=False,
            )
            assert proc.returncode == 0, f"{name}: {proc.stdout}{proc.stderr}"
            assert "TS5023" not in proc.stdout + proc.stderr
            assert "TS5083" not in proc.stdout + proc.stderr


def test_lint_anchors_relative_paths_to_shell_cwd(tmp_path, monkeypatch):
    project = tmp_path / "proj"
    other = tmp_path / "other"
    (project / "src").mkdir(parents=True)
    other.mkdir()
    (project / "tsconfig.json").write_text("{}", encoding="utf-8")
    (project / "src" / "app.ts").write_text("export const x = 1;\n", encoding="utf-8")

    # Process cwd is `other` (no tsconfig), shell cwd is `project` (has tsconfig).
    monkeypatch.chdir(other)
    ops = ShellFileOperations(LocalEnvironment(cwd=str(project)), cwd=str(project))
    assert ops.linter._has_ancestor_tsconfig("src/app.ts") is True

    recorded: list[tuple[str, str]] = []
    with patch("tools.builtin.files.lint._lsp_deferred.record_write",
               side_effect=lambda p, c: recorded.append((p, c))):
        ops.linter.record_write("src/app.ts", "export const x = 2;\n")
    assert recorded == [(os.path.abspath(str(project / "src" / "app.ts")), "export const x = 2;\n")]


# ── 2. search.py ──────────────────────────────────────────────────────────


def test_search_multi_path_blocks_vault_and_nt_namespace(tmp_path, monkeypatch):
    hermes_home = tmp_path / ".hermes"
    vault = hermes_home / "vault"
    vault.mkdir(parents=True)
    (vault / "vault.json").write_text("TOP_SECRET_CANARY\n", encoding="utf-8")
    safe = tmp_path / "safe"
    safe.mkdir()
    (safe / "ok.txt").write_text("PUBLIC_TOKEN\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    ops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)), cwd=str(tmp_path))

    # Multi-path combining safe dir + blocked vault must search only safe dir.
    r_mixed = ops.search("TOP_SECRET_CANARY", path=f"{safe}, {vault}", target="content")
    assert r_mixed.error is None
    assert r_mixed.total_count == 0
    assert "blocked" in (r_mixed.warning or "").lower()

    # Valid hits in safe dir still return while vault is blocked.
    r_safe = ops.search("PUBLIC_TOKEN", path=f"{safe}, {vault}", target="content")
    assert r_safe.error is None and r_safe.total_count == 1
    assert "blocked" in (r_safe.warning or "").lower()

    # NT namespace path + blocked vault with no allowed roots refuses search directly.
    r_all_blocked = ops.searcher._try_multi_path_search(
        "x", f"\\\\?\\UNC\\server\\share\\file, {vault}", "content", None, 10, 0, "content", 0
    )
    assert r_all_blocked is not None and r_all_blocked.error is not None
    assert "blocked" in r_all_blocked.error.lower()


def test_search_zero_match_probe_filters_blocked_credential_paths(tmp_path, monkeypatch):
    if shutil.which("rg") is None:
        pytest.skip("rg not installed")
    hermes_home = tmp_path / ".hermes"
    vault = hermes_home / "vault"
    vault.mkdir(parents=True)
    (vault / "secret.txt").write_text("CANARY_ZERO_MATCH\n", encoding="utf-8")
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "readme.txt").write_text("nothing relevant\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    # Case 1: Only blocked file matches -> warning suppressed completely.
    ops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)), cwd=str(tmp_path))
    with patch.object(ops.searcher, "_run_rg_bounded", return_value=ExecuteResult(
        stdout=f"{vault}/secret.txt:3\n", exit_code=0,
    )):
        assert ops.searcher._zero_match_probe("canary_zero_match", str(tmp_path), None) is None

    # Case 2: One blocked + one allowed -> recomputed total and count exclude blocked path.
    with patch.object(ops.searcher, "_run_rg_bounded", return_value=ExecuteResult(
        stdout=f"{vault}/secret.txt:5\n{proj}/readme.txt:2\n", exit_code=0,
    )):
        hint = ops.searcher._zero_match_probe("canary_zero_match", str(tmp_path), None)
    assert hint is not None
    hint_text = hint.text() if hasattr(hint, "text") else str(hint)
    assert "secret.txt" not in hint_text
    assert "2 case-insensitive match(es) in 1 file(s)" in hint_text
    assert "readme.txt" in hint_text


def test_search_find_dash_prefixed_relative_dirs_and_remote_no_local_resolve(tmp_path):
    if shutil.which("find") is None or shutil.which("grep") is None:
        pytest.skip("find/grep not installed")
    dash_dir = tmp_path / "-dashroot"
    sub = dash_dir / "nested_dir"
    sub.mkdir(parents=True)
    (sub / "hit.txt").write_text("DASH_FIND_NEEDLE\n", encoding="utf-8")

    ops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)), cwd=str(tmp_path))

    # _search_directories_with_find on dash-leading relative path.
    dirs, _limit = ops.searcher._search_directories_with_find("nested_*", "-dashroot", 10)
    assert any("nested_dir" in d for d in dirs), dirs

    # _search_with_grep_pruned on dash-leading relative path.
    r_pruned = ops.searcher._search_with_grep_pruned("DASH_FIND_NEEDLE", "-dashroot", "*.txt", 10, 0, "content", 0, [])
    assert r_pruned.error is None and r_pruned.total_count == 1

    # _search_files (find fallback) on dash-leading relative path.
    real_has = ops.shell.has_command
    with patch.object(ops.shell, "has_command", side_effect=lambda c, cwd=None: False if c == "rg" else real_has(c, cwd=cwd)):
        r_files = ops.search("*.txt", path="-dashroot", target="files")
    assert r_files.error is None and any("hit.txt" in f for f in r_files.files)

    # Remote backend (host_fs=False): _search_directories_with_find / _filter_hidden_descendants
    # must NEVER call local Path.resolve().
    def _remote_reply(cmd, _kw):
        if "command -v find" in cmd:
            return {"output": "yes\n", "returncode": 0}
        if cmd.startswith("find "):
            return {"output": "/remote/.cfg/keep\n/remote/.cfg/.secret/skip\n", "returncode": 0}
        return {"output": "", "returncode": 1}

    remote_env = _FakeRemoteEnv(_remote_reply)
    remote_ops = ShellFileOperations(remote_env, cwd="/remote")
    with patch.object(Path, "resolve", side_effect=AssertionError("local Path.resolve called for remote backend")):
        r_dirs, _ = remote_ops.searcher._search_directories_with_find("*", "/remote/.cfg", 10)
    assert r_dirs == ["/remote/.cfg/keep"]


def test_search_rg_passes_no_config_immune_to_ripgrep_config_path(tmp_path, monkeypatch):
    if shutil.which("rg") is None:
        pytest.skip("rg not installed")
    cfg = tmp_path / "hostile.ripgreprc"
    cfg.write_text(
        "--color=always\n"
        "--smart-case\n"
        "--column\n"
        "--with-filename\n"
        "--trim\n"
        "--fixed-strings\n"
        "--glob=!*.skipme\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("RIPGREP_CONFIG_PATH", str(cfg))

    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "code.py").write_text("  match_line = 1\n  MATCH_LINE = 2\n", encoding="utf-8")
    (proj / "ignored.skipme").write_text("match_line = 99\n", encoding="utf-8")

    ops = ShellFileOperations(LocalEnvironment(cwd=str(proj)), cwd=str(proj))
    # Case-sensitive regex still works despite --smart-case / --fixed-strings, output parses despite --color/--column/--trim,
    # and the user's --glob=!*.skipme file-selection rule is preserved.
    r_content = ops.search("match_l.ne", path=str(proj), target="content")
    assert r_content.error is None
    assert r_content.total_count == 1
    assert r_content.matches[0].line_number == 1
    assert r_content.matches[0].content.startswith("  match_line")

    r_files = ops.search("*", path=str(proj), target="files")
    assert r_files.error is None
    assert any(f.endswith("code.py") for f in r_files.files)
    assert not any(f.endswith("ignored.skipme") for f in r_files.files)

    hmc = ops.searcher.hidden_match_counts("match_l.ne", str(proj), None)
    assert hmc is not None and sum(hmc.values()) == 1


def test_search_count_mode_parses_valid_rows_before_pagination():
    raw = ExecuteResult(
        stdout="noise without colon\nnot_a_count:abc\na.py:2\nb.py:5\nc.py:1\n",
        exit_code=0,
    )
    r = _parse_search_output(raw, "count", limit=2, offset=1, context=0)
    assert r.counts == {"b.py": 5, "c.py": 1}
    assert r.total_count == 8
    assert r.truncated is False

    r_short = _parse_search_output(raw, "count", limit=1, offset=0, context=0)
    assert r_short.counts == {"a.py": 2}
    assert r_short.total_count == 8
    assert r_short.truncated is True


# ── 3. v4a.py ─────────────────────────────────────────────────────────────


def test_v4a_parser_fixes_end_before_begin_hints_move_and_add_lines():
    # Stray *** End Patch before *** Begin Patch must not truncate patch.
    text = (
        "*** End Patch\n"
        "*** Begin Patch\n"
        "*** Update File: a.py\n"
        "@@ def target():\n"
        "+    # added\n"
        "*** End Patch\n"
    )
    ops, err = parse_v4a_patch(text)
    assert err is None and len(ops) == 1
    assert ops[0].operation is OperationType.UPDATE
    assert ops[0].hunks[0].context_hint == "def target():"

    # Unified-diff range header without/with trailing context.
    assert _parse_hunk_hint("@@ -1,2 +1,3 @@") is None
    assert _parse_hunk_hint("@@ -1,2 +1,3 @@ def target():") == "def target():"
    assert _parse_hunk_hint("@@ def target(): @@") == "def target():"
    assert _parse_hunk_hint("@@ def target():") == "def target():"
    assert _parse_hunk_hint("@@ @@") is None
    assert _parse_hunk_hint("@@") is None

    # MOVE without '->' triggers explicit parse error instead of silently returning ([], None).
    mv_ops, mv_err = parse_v4a_patch("*** Begin Patch\n*** Move File: old.txt\n*** End Patch\n")
    assert mv_ops == [] and mv_err is not None and "missing destination path" in mv_err

    # Non-'+' lines inside ADD hunks must be rejected by parser.
    for bad_line in (" context", "-removed", "bare line"):
        add_ops, add_err = parse_v4a_patch(
            f"*** Begin Patch\n*** Add File: new.txt\n+good\n{bad_line}\n*** End Patch\n"
        )
        assert add_ops == [] and add_err is not None and "expected only '+' lines" in add_err


def test_v4a_validate_overlay_addition_only_hint_break_on_error_and_large_move(tmp_path):
    fops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)), cwd=str(tmp_path))

    # Multi-hunk: hunk 1 is addition-only with single-sided hint; hunk 2 modifies inserted line.
    mod = tmp_path / "mod.py"
    mod.write_text("def target():\n    return 1\n\ndef tail():\n    return 2\n", encoding="utf-8")
    patch_text = (
        "*** Begin Patch\n"
        f"*** Update File: {mod}\n"
        "@@ def target():\n"
        "+    temp_val = 10\n"
        "@@\n"
        "-    temp_val = 10\n"
        "+    temp_val = 99\n"
        "*** End Patch\n"
    )
    ops, err = parse_v4a_patch(patch_text)
    assert err is None
    res = apply_v4a_operations(ops, fops)
    assert res.success is True, res.error
    assert mod.read_text(encoding="utf-8") == "def target():\n    temp_val = 99\n    return 1\n\ndef tail():\n    return 2\n"

    # Unified range header @@ -1,2 +1,2 @@ must not be treated as a literal text hint.
    range_patch = (
        "*** Begin Patch\n"
        f"*** Update File: {mod}\n"
        "@@ -1,2 +1,2 @@\n"
        "-    temp_val = 99\n"
        "+    temp_val = 100\n"
        "*** End Patch\n"
    )
    ops_r, err_r = parse_v4a_patch(range_patch)
    assert err_r is None
    assert apply_v4a_operations(ops_r, fops).success is True
    assert "temp_val = 100" in mod.read_text(encoding="utf-8")

    # Phase 2 stops (break) on first op failure instead of applying later ops.
    f1, f2, f3 = tmp_path / "f1.txt", tmp_path / "f2.txt", tmp_path / "f3.txt"
    for f, c in ((f1, "one\n"), (f2, "two\n"), (f3, "three\n")):
        f.write_text(c, encoding="utf-8")
    real_write = fops.write_file

    def fail_on_f2(path, content, **kw):
        if Path(path) == f2:
            return SimpleNamespace(error="simulated disk failure")
        return real_write(path, content, **kw)

    three_ops, _ = parse_v4a_patch(
        "*** Begin Patch\n"
        f"*** Update File: {f1}\n@@\n-one\n+ONE\n"
        f"*** Update File: {f2}\n@@\n-two\n+TWO\n"
        f"*** Update File: {f3}\n@@\n-three\n+THREE\n"
        "*** End Patch\n"
    )
    with patch.object(fops, "write_file", side_effect=fail_on_f2):
        r_fail = apply_v4a_operations(three_ops, fops)
    assert r_fail.success is False
    assert f1.read_text() == "ONE\n"
    assert f2.read_text() == "two\n"
    assert f3.read_text() == "three\n", "phase 2 should have stopped after f2 failed!"

    # MOVE validation uses _read_checked so files exceeding _RAW_READ_MAX_BYTES can still move.
    import tools.builtin.files.operations as fo_mod
    big_src = tmp_path / "big_src.log"
    big_dst = tmp_path / "big_dst.log"
    big_src.write_text("x" * 200, encoding="utf-8")
    with patch.object(fo_mod, "_RAW_READ_MAX_BYTES", 64):
        mv_ops, mv_err = parse_v4a_patch(f"*** Begin Patch\n*** Move File: {big_src} -> {big_dst}\n*** End Patch\n")
        assert mv_err is None
        r_mv = apply_v4a_operations(mv_ops, fops)
    assert r_mv.success is True, r_mv.error
    assert not big_src.exists() and big_dst.read_text() == "x" * 200


# ── 4. fuzzy.py ───────────────────────────────────────────────────────────


def test_fuzzy_map_normalized_positions_does_not_swallow_leading_whitespace():
    assert _map_normalized_positions("   foo", " foo", [(1, 4)]) == [(3, 6)]
    assert _map_normalized_positions("   foo", " foo", [(0, 4)]) == [(0, 6)]
    assert _map_normalized_positions("a   b   c", "a b c", [(2, 3)]) == [(4, 5)]
    assert _map_normalized_positions("a   b   c", "a b c", [(0, 3)]) == [(0, 5)]
    assert _map_normalized_positions("a   b   c", "a b c", [(2, 4)]) == [(4, 8)]
    assert _map_normalized_positions("a   b   c", "a b c", [(1, 3)]) == [(1, 5)]


def test_fuzzy_preserve_unicode_inside_multichar_expansion():
    # Changing '--' to '-' inside an em-dash must not silently no-op.
    assert _preserve_unicode_in_replacement("a—b", "a-b", _unicode_edit_plan("a--b", "a-b")) == "a-b"
    # Inserting inside an em-dash must not duplicate '—'.
    assert _preserve_unicode_in_replacement("a—b", "a-X-b", _unicode_edit_plan("a--b", "a-X-b")) == "a-X-b"
    # Editing inside ellipsis '...' -> '..' must drop the third dot.
    assert _preserve_unicode_in_replacement("foo … bar", "foo .. bar", _unicode_edit_plan("foo ... bar", "foo .. bar")) == "foo .. bar"
    # Whole em-dash outside edited span is still preserved verbatim.
    assert _preserve_unicode_in_replacement("foo — bar", "baz -- bar", _unicode_edit_plan("foo -- bar", "baz -- bar")) == "baz — bar"


def test_fuzzy_context_aware_performance_and_identical_before_escape_drift():
    # 5,000-line input with repeated boilerplate must complete quickly (far below 12.5s).
    lines = [f"item_{i % 50:02d} = compute_value({i % 20}, flag=True)" for i in range(5000)]
    big = "\n".join(lines) + "\n"
    pat = "nonexistent_anchor_xyz = compute_other(99)\nsecond_missing_line = 42"

    t0 = time.monotonic()
    assert _strategy_context_aware(big, pat) == []
    elapsed_miss = time.monotonic() - t0
    assert elapsed_miss < 1.0, f"_strategy_context_aware miss took {elapsed_miss:.2f}s"

    # Multi-match short-circuit with max_matches=2.
    match_pat = "item_00 = compute_value(0, flag=False)\nitem_01 = compute_value(1, flag=True)"
    t1 = time.monotonic()
    hits = _strategy_context_aware(big, match_pat, max_matches=2)
    elapsed_hit = time.monotonic() - t1
    assert len(hits) == 2
    assert elapsed_hit < 0.5, f"_strategy_context_aware short-circuit took {elapsed_hit:.2f}s"

    # Identical old_string == new_string must report IDENTICAL_STRINGS_ERROR even with doubled backslashes.
    content = r"path = 'a\b'" + "\n"
    same = r"path = 'a\\b'"
    _out, count, _strat, err = fuzzy_find_and_replace(content, same, same)
    assert count == 0 and err == IDENTICAL_STRINGS_ERROR


# ── 5. extract.py ─────────────────────────────────────────────────────────


def test_extract_notebook_malformed_worksheets_and_size_limit(tmp_path, monkeypatch):
    # Non-list worksheets / non-list cells raise ExtractionError instead of TypeError.
    for payload in (
        {"nbformat": 3, "worksheets": "not-a-list"},
        {"nbformat": 3, "worksheets": [{"cells": 123}]},
    ):
        nb = tmp_path / "bad.ipynb"
        nb.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ExtractionError, match="no cells"):
            _extract_notebook(str(nb))

    # MAX_DOCUMENT_BYTES enforced before opening .ipynb.
    huge_nb = tmp_path / "huge.ipynb"
    huge_nb.write_text(json.dumps({"cells": [{"cell_type": "markdown", "source": "hi"}]}), encoding="utf-8")
    monkeypatch.setattr(extract_mod, "MAX_DOCUMENT_BYTES", 5)
    with pytest.raises(ExtractionError, match="too large"):
        extract_document_text(str(huge_nb))


def test_extract_xlsx_xxe_refused_and_malformed_sheet_surfaces_placeholder(tmp_path):
    pytest.importorskip("defusedxml")
    wb_xml = (
        f'<workbook xmlns="{_NS_S}" xmlns:r="{_R_NS}"><sheets>'
        '<sheet name="Good" r:id="rId1"/><sheet name="Bad" r:id="rId2"/></sheets></workbook>'
    )
    rels_xml = (
        f'<Relationships xmlns="{_RELS_NS}">'
        '<Relationship Id="rId1" Target="worksheets/sheet1.xml"/>'
        '<Relationship Id="rId2" Target="worksheets/sheet2.xml"/></Relationships>'
    )
    good_sheet = f'<worksheet xmlns="{_NS_S}"><sheetData><row><c t="inlineStr"><is><t>OK</t></is></c></row></sheetData></worksheet>'

    # Even with a valid sheet1, XXE/DOCTYPE in sheet2 MUST raise ExtractionError.
    xxe_book = tmp_path / "xxe.xlsx"
    xxe_sheet = (
        '<!DOCTYPE worksheet [<!ENTITY x "INJECT">]>'
        f'<worksheet xmlns="{_NS_S}"><sheetData><row><c t="inlineStr"><is><t>&x;</t></is></c></row></sheetData></worksheet>'
    )
    _write_xlsx(xxe_book, wb_xml, rels_xml, {
        "xl/worksheets/sheet1.xml": good_sheet,
        "xl/worksheets/sheet2.xml": xxe_sheet,
    })
    with pytest.raises(ExtractionError, match="Refused XML"):
        _extract_xlsx(str(xxe_book))

    # Malformed XML in sheet2 surfaces a visible placeholder instead of silently dropping the sheet.
    malformed_book = tmp_path / "malformed.xlsx"
    _write_xlsx(malformed_book, wb_xml, rels_xml, {
        "xl/worksheets/sheet1.xml": good_sheet,
        "xl/worksheets/sheet2.xml": "<worksheet><broken",
    })
    txt = _extract_xlsx(str(malformed_book))
    assert "OK" in txt and "Sheet: Bad" in txt and "Malformed XML" in txt


def test_extract_sqlite_wal_fallback_timeout_and_cell_safety(tmp_path, monkeypatch):
    # Real WAL database: ?mode=ro reads uncheckpointed WAL rows without immutable warning.
    db = tmp_path / "live.sqlite"
    writer = sqlite3.connect(str(db))
    try:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("CREATE TABLE events (id INTEGER PRIMARY KEY, body TEXT)")
        writer.execute("INSERT INTO events (body) VALUES ('committed_wal_row')")
        writer.commit()
        wal_file = Path(f"{db}-wal")
        assert wal_file.is_file() and wal_file.stat().st_size > 0

        text = _extract_sqlite(str(db))
        assert "committed_wal_row" in text
        assert "WARNING: Opened SQLite DB in immutable mode" not in text

        # Simulate lock/permission error on ?mode=ro -> falls back to immutable=1 with stale-WAL warning.
        real_connect = sqlite3.connect

        def locked_ro(database, *args, **kwargs):
            if "mode=ro" in str(database) and "immutable=1" not in str(database):
                raise sqlite3.OperationalError("attempt to write a readonly database")
            return real_connect(database, *args, **kwargs)

        with patch("sqlite3.connect", side_effect=locked_ro):
            imm_unck = _extract_sqlite(str(db))
        assert "WARNING: Opened SQLite DB in immutable mode" in imm_unck
        assert wal_file.name in imm_unck

        # Checkpoint schema so immutable=1 sees the table too, while newer WAL rows remain warned.
        writer.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        writer.execute("INSERT INTO events (body) VALUES ('newer_wal_only')")
        writer.commit()
        assert wal_file.stat().st_size > 0
        with patch("sqlite3.connect", side_effect=locked_ro):
            imm_text = _extract_sqlite(str(db))
        assert "WARNING: Opened SQLite DB in immutable mode" in imm_text
        assert wal_file.name in imm_text
        assert "events" in imm_text and "newer_wal_only" not in imm_text
    finally:
        writer.close()

    # Progress handler deadline triggers ExtractionError on a real SQLite query.
    slow_db = tmp_path / "slow.sqlite"
    sc = sqlite3.connect(str(slow_db))
    sc.execute("CREATE TABLE t (x INT)")
    sc.executemany("INSERT INTO t VALUES (?)", [(i,) for i in range(5000)])
    sc.commit()
    sc.close()
    monkeypatch.setattr(extract_mod, "_SQLITE_PROGRESS_TIMEOUT_SECONDS", 0.0)
    monkeypatch.setattr(extract_mod, "_SQLITE_PROGRESS_INTERVAL", 1)
    with pytest.raises(ExtractionError, match="interrupted"):
        _extract_sqlite(str(slow_db))

    # Huge string and huge int truncate cleanly without unbounded str() conversion.
    huge_str = "A" * 2_000_000
    t0 = time.monotonic()
    cell_s = _sqlite_cell(huge_str)
    assert len(cell_s) == 80 and cell_s.endswith("…")
    assert time.monotonic() - t0 < 0.05
    huge_int = 1 << 5000
    assert _sqlite_cell(huge_int).startswith("<int ~")


def test_extract_anydoc_bytes_needs_ocr_pdftotext_dash_and_col_index(tmp_path, monkeypatch):
    class NeedsOcrError(Exception):
        def __init__(self, pages):
            super().__init__("needs ocr")
            self.pages = pages

    mod = SimpleNamespace(
        NeedsOcrError=NeedsOcrError,
        to_markdown_bytes=lambda _b: (_ for _ in ()).throw(NeedsOcrError([1, 4])),
        to_markdown=lambda _p, **_kw: "HOSTED OCR OK",
    )
    monkeypatch.delenv("FIRECRAWL_API_KEY", raising=False)
    with patch.object(extract_mod, "_anydoc", return_value=mod):
        warn = _extract_anydoc_bytes(b"%PDF-1.7", "/docs/my scan.pdf")
    assert "[NEEDS OCR: pages 1, 4" in warn
    assert "/docs/my scan.pdf" in warn  # real display path, not a temp file path

    monkeypatch.setenv("FIRECRAWL_API_KEY", "fc-test-key")
    with patch.object(extract_mod, "_anydoc", return_value=mod):
        assert _extract_anydoc_bytes(b"%PDF-1.7", "/docs/my scan.pdf") == "HOSTED OCR OK\n"

    # Real pdftotext on dash-prefixed filename '-h.pdf' must not print help text.
    if shutil.which("pdftotext") is not None:
        dash_pdf = tmp_path / "-h.pdf"
        dash_pdf.write_bytes(b"not a real pdf")
        monkeypatch.chdir(tmp_path)
        assert _pdf_page_texts("-h.pdf") is None

    # ASCII-only _col_index.
    assert _col_index("A1") == 0
    assert _col_index("AB7") == 27
    assert _col_index("ab7") == 27
    assert _col_index("é1") == 0
    assert _col_index("Δ1") == 0


# ── 6. escapes.py ─────────────────────────────────────────────────────────


def test_escapes_quote_regex_no_redos_on_20k_backslashes():
    payload_single_escaped_tail = "\\" * 20_000 + "a\\'"
    payload_many_before_quote = "\\" * 20_000 + "'"
    t0 = time.monotonic()
    # Leading run of 20k backslashes followed by 'a' + single \': only the \' precedes a quote.
    assert _quote_escapes_all_spurious(payload_single_escaped_tail) is True
    # 20k backslashes directly before ' is NOT a single spurious backslash.
    assert _quote_escapes_all_spurious(payload_many_before_quote) is False
    old_out, new_out = maybe_correct_quote_escaping(payload_single_escaped_tail, payload_single_escaped_tail, "plain")
    elapsed = time.monotonic() - t0
    assert old_out == payload_single_escaped_tail and new_out == payload_single_escaped_tail
    assert elapsed < 0.1, f"escapes.py backtracking took {elapsed:.3f}s"
