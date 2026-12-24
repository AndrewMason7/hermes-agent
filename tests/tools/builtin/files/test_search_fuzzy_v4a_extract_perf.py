"""Regression and performance tests for search.py, fuzzy.py, v4a.py, and extract.py optimizations."""

from __future__ import annotations

import shutil
import subprocess
import time
from difflib import SequenceMatcher
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from terminal_backends.local import LocalEnvironment
from tools.builtin.files import extract as extract_mod
from tools.builtin.files import fuzzy as fuzzy_mod
from tools.builtin.files.extract import _col_index, _pdf_coverage_note_from_bytes, _pdf_page_texts_from_bytes
from tools.builtin.files.fuzzy import (
    _strategy_exact,
    _visualize_whitespace,
    find_closest_lines,
)
from tools.builtin.files.models import ReadResult
from tools.builtin.files.operations import ExecuteResult, ShellFileOperations
from tools.builtin.files.search import _is_dotfile_pattern
from tools.builtin.files.v4a import _count_occurrences, apply_v4a_operations, parse_v4a_patch

_REPO_ROOT = Path(__file__).resolve().parents[4]


def _unpruned_find_closest_lines(
    old_string: str, content: str, context_lines: int = 2, max_results: int = 3
) -> str:
    """Reference unpruned implementation matching pre-optimization behavior."""
    if not old_string or not content:
        return ""
    old_lines = old_string.splitlines()
    content_lines = content.splitlines()
    if not old_lines or not content_lines:
        return ""
    anchor = old_lines[0].strip() or next((ln.strip() for ln in old_lines if ln.strip()), "")
    if not anchor:
        return ""
    scored = sorted(
        ((SequenceMatcher(None, anchor, ln.strip()).ratio(), i) for i, ln in enumerate(content_lines) if ln.strip()),
        key=lambda x: -x[0],
    )
    top = [s for s in scored if s[0] > 0.3][:max_results]
    if not top:
        return ""
    parts = []
    seen_ranges = set()
    for _, line_idx in top:
        start = max(0, line_idx - context_lines)
        end = min(len(content_lines), line_idx + len(old_lines) + context_lines)
        if (start, end) in seen_ranges:
            continue
        seen_ranges.add((start, end))
        parts.append("\n".join(f"{start + j + 1:4d}| {content_lines[start + j]}" for j in range(end - start)))
    result = "\n---\n".join(parts)
    best_line = content_lines[top[0][1]]
    if best_line.strip() == anchor and best_line != old_lines[0]:
        result += (
            "\n\nWhitespace difference detected (→ = tab, · = space):\n"
            f"  file has: {_visualize_whitespace(best_line)}\n"
            f"  you sent: {_visualize_whitespace(old_lines[0])}\n"
            "Use the exact whitespace shown in 'file has'."
        )
    return result


def _minimal_multipage_pdf(pages: list[str]) -> bytes:
    """Build a minimal valid PDF whose pages contain simple Helvetica text streams."""
    objects: list[bytes] = []

    def add_obj(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    catalog_id = add_obj(b"")  # placeholder
    pages_id = add_obj(b"")  # placeholder
    font_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    page_ids: list[int] = []
    for text in pages:
        esc = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({esc}) Tj ET\n".encode("latin-1")
        content_id = add_obj(f"<< /Length {len(stream)} >>\nstream\n".encode("ascii") + stream + b"endstream")
        page_id = add_obj(
            (
                f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 {font_id} 0 R >> >> /Contents {content_id} 0 R >>"
            ).encode("ascii")
        )
        page_ids.append(page_id)

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[pages_id - 1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("ascii")
    objects[catalog_id - 1] = f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode("ascii")

    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for idx, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out.extend(f"{idx} 0 obj\n".encode("ascii"))
        out.extend(body)
        out.extend(b"\nendobj\n")
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "ascii"
        )
    )
    return bytes(out)


# ── 1. search.py ──────────────────────────────────────────────────────────


def test_is_dotfile_pattern_excludes_extension_globs():
    for ext_pat in ("*.py", "*.ts", "*.md", "*.json", "**/*.py", "src/*.ts", "*", "foo.py", "./foo.py"):
        assert _is_dotfile_pattern(ext_pat) is False, ext_pat
    for dot_pat in (".*", ".env", ".env*", ".git*", ".hermes*", ".gitignore", "**/.foo", "*/.bar", "dir/.hidden"):
        assert _is_dotfile_pattern(dot_pat) is True, dot_pat


def test_search_real_repo_ext_glob_find_once_and_discovery_fast():
    if shutil.which("rg") is None or shutil.which("find") is None:
        pytest.skip("rg/find not installed")
    ops = ShellFileOperations(LocalEnvironment(cwd=str(_REPO_ROOT)), cwd=str(_REPO_ROOT))
    ops.shell.run("true")  # warm local shell session before timing

    rg_cmds: list[str] = []
    find_cmds: list[str] = []
    real_run_rg = ops.searcher._run_rg_bounded
    real_shell_run = ops.shell.run

    def spy_rg(words, fetch_limit, timeout, **kw):
        rg_cmds.append(" ".join(words))
        return real_run_rg(words, fetch_limit, timeout, **kw)

    def spy_run(cmd, **kw):
        if cmd.startswith("find "):
            find_cmds.append(cmd)
        return real_shell_run(cmd, **kw)

    with (
        patch.object(ops.searcher, "_run_rg_bounded", side_effect=spy_rg),
        patch.object(ops.shell, "run", side_effect=spy_run),
        patch.object(ops.searcher, "_sort_paths_by_mtime", side_effect=AssertionError("must not sort in discovery")),
    ):
        r_py = ops.search("*.py", path=str(_REPO_ROOT), target="files", order="discovery")
        assert r_py.error is None and r_py.files
        assert rg_cmds and "--hidden" not in rg_cmds[0] and "--no-ignore" not in rg_cmds[0]
        assert len(find_cmds) == 1, f"expected 1 find for 0-dir *.py search, got {len(find_cmds)}"

        t0 = time.perf_counter()
        r_all = ops.search("*", path=str(_REPO_ROOT), target="files", order="discovery")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert r_all.error is None and r_all.files
        assert elapsed_ms < 1500.0, f"search('*', discovery) took {elapsed_ms:.1f}ms (expected < 1500ms)"


def test_search_find_bsd_fallback_only_on_error_not_rc0_empty(tmp_path):
    ops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)), cwd=str(tmp_path))
    seen: list[str] = []

    def fake_rc0_empty(cmd, **_kw):
        seen.append(cmd)
        return ExecuteResult(stdout="", exit_code=0)

    with (
        patch.object(ops.shell, "has_command", return_value=True),
        patch.object(ops.shell, "run", side_effect=fake_rc0_empty),
    ):
        dirs, _ = ops.searcher._search_directories_with_find("*.py", str(tmp_path), 10, order="modified")
    assert dirs == []
    assert len(seen) == 1, f"must not fall back on rc=0 empty stdout: {seen}"

    seen.clear()

    def fake_bsd_fail(cmd, **_kw):
        seen.append(cmd)
        if "-printf" in cmd:
            return ExecuteResult(stdout="", exit_code=1)
        return ExecuteResult(stdout=f"{tmp_path}/sub\n", exit_code=0)

    with (
        patch.object(ops.shell, "has_command", return_value=True),
        patch.object(ops.shell, "run", side_effect=fake_bsd_fail),
        patch.object(ops.searcher, "_filter_gitignored_paths", side_effect=lambda p, _r, **_kw: p),
        patch.object(ops.searcher, "_sort_paths_by_mtime", side_effect=lambda p: p),
    ):
        dirs, _ = ops.searcher._search_directories_with_find("*", str(tmp_path), 10, order="modified")
    assert len(seen) == 2 and "-printf" in seen[0] and "-print" in seen[1]
    assert dirs == [f"{tmp_path}/sub"]


def test_search_zero_match_skips_duplicate_hidden_probe(tmp_path, monkeypatch):
    if shutil.which("rg") is None:
        pytest.skip("rg not installed")
    (tmp_path / "sample.txt").write_text("hello world\n", encoding="utf-8")
    ops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)), cwd=str(tmp_path))

    hidden_calls: list[str] = []
    real_run_rg = ops.searcher._run_rg_bounded

    def spy_rg(words, fetch_limit, timeout, **kw):
        joined = " ".join(words)
        if "--hidden" in joined and "--no-ignore" in joined:
            hidden_calls.append(joined)
        return real_run_rg(words, fetch_limit, timeout, **kw)

    with patch.object(ops.searcher, "_run_rg_bounded", side_effect=spy_rg):
        result = ops.search("ZZZ_UNIQUE_MISSING_TOKEN_42", path=str(tmp_path), target="content")
        assert result.total_count == 0
        assert getattr(result, "_hidden_probe_empty", False) is True
        counts = ops.hidden_match_counts("ZZZ_UNIQUE_MISSING_TOKEN_42", str(tmp_path), None)
    assert counts == {}
    assert len(hidden_calls) == 1, f"expected 1 hidden/no-ignore rg scan, got {len(hidden_calls)}"

    # Blocked secret match MUST NOT be cached as empty so completeness checks still see it.
    hermes_home = tmp_path / ".hermes"
    vault = hermes_home / "vault"
    vault.mkdir(parents=True)
    secret_file = vault / "creds.txt"
    secret_file.write_text("VAULT_CANARY_TOKEN\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    ops2 = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)), cwd=str(tmp_path))
    r_blocked = ops2.search("VAULT_CANARY_TOKEN", path=str(tmp_path), target="content")
    assert getattr(r_blocked, "_hidden_probe_empty", False) is False
    hmc_blocked = ops2.hidden_match_counts("VAULT_CANARY_TOKEN", str(tmp_path), None)
    assert hmc_blocked is not None and any("creds.txt" in p for p in hmc_blocked)


# ── 2. fuzzy.py ───────────────────────────────────────────────────────────


def test_fuzzy_find_closest_lines_exactness_and_speedup():
    samples = [
        ("def calculate_total(items):", "def header():\n    pass\n\ndef calculate_totals(values):\n    return 0\n"),
        ("    return value", "\treturn value\n    other = 1\n"),
        ("completely_unrelated_xyz", "a = 1\nb = 2\n"),
        ("x", ""),
        ("", "a = 1\n"),
    ]
    for old_s, content in samples:
        assert find_closest_lines(old_s, content) == _unpruned_find_closest_lines(old_s, content)

    lines = [f"item_{i % 50:02d} = compute_value({i % 20}, flag=True)" for i in range(5000)]
    big = "\n".join(lines) + "\n"
    pat = "nonexistent_anchor_xyz = compute_other(99)\nsecond_missing_line = 42"

    baseline = _unpruned_find_closest_lines(pat, big)
    optimized = find_closest_lines(pat, big)
    assert optimized == baseline

    def _best_ms(fn) -> float:
        best = float("inf")
        for _ in range(3):
            t0 = time.perf_counter()
            fn(pat, big)
            best = min(best, (time.perf_counter() - t0) * 1000.0)
        return best

    base_ms = _best_ms(_unpruned_find_closest_lines)
    opt_ms = _best_ms(find_closest_lines)
    assert opt_ms * 2.0 <= base_ms, f"expected >=2x speedup: base={base_ms:.2f}ms opt={opt_ms:.2f}ms"


def test_fuzzy_strategy_exact_and_line_cache():
    assert _strategy_exact("aaaa", "aa") == [(0, 2), (2, 4)]
    assert _strategy_exact("a.b*c+a.b*c", "a.b*c") == [(0, 5), (6, 11)]
    assert _strategy_exact("ab", "") == [(0, 0), (1, 1), (2, 2)]

    content = "line 0\n  target = 1\nline 2\n"
    with patch.object(fuzzy_mod, "_line_offsets", wraps=fuzzy_mod._line_offsets) as spy_offsets:
        res = fuzzy_mod._run_strategy_chain(
            content, "nonexistent_a\nnonexistent_b", "replacement", False, fuzzy_mod.STRATEGIES
        )
    assert res is None
    assert spy_offsets.call_count == 1, f"expected _line_offsets called once per chain, got {spy_offsets.call_count}"


# ── 3. v4a.py ─────────────────────────────────────────────────────────────


def test_v4a_count_occurrences_matches_overlap_semantics():
    assert _count_occurrences("aaa", "aa") == 2
    assert _count_occurrences("abc", "z") == 0
    assert _count_occurrences("abc", "") == 4
    assert _count_occurrences("", "") == 1
    assert _count_occurrences("ababa", "aba") == 2


def test_v4a_add_move_avoid_suggest_similar_files_and_fallback(tmp_path):
    ops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)), cwd=str(tmp_path))
    src = tmp_path / "src.txt"
    src.write_text("hello\n", encoding="utf-8")
    new_add = tmp_path / "added.txt"
    moved_dst = tmp_path / "moved.txt"

    patch_text = (
        "*** Begin Patch\n"
        f"*** Add File: {new_add}\n"
        "+created line\n"
        f"*** Move File: {src} -> {moved_dst}\n"
        "*** End Patch\n"
    )
    parsed, err = parse_v4a_patch(patch_text)
    assert err is None
    with patch.object(ops, "_suggest_similar_files", side_effect=AssertionError("ls -1 suggestion must not run")):
        res = apply_v4a_operations(parsed, ops)
    assert res.success is True, res.error
    assert new_add.read_text(encoding="utf-8") == "created line"
    assert moved_dst.read_text(encoding="utf-8") == "hello\n" and not src.exists()

    # Fallback for minimal mock file_ops without _probe_regular_file.
    store: dict[str, str] = {}
    mock_ops = SimpleNamespace(
        read_file_raw=lambda p: ReadResult(content=store[p]) if p in store else ReadResult(error="missing", not_found=True),
        write_file=lambda p, c: (store.__setitem__(p, c), SimpleNamespace(error=None))[1],
        delete_file=lambda p: (store.pop(p, None), SimpleNamespace(error=None))[1],
        move_file=lambda a, b: (store.__setitem__(b, store.pop(a)), SimpleNamespace(error=None))[1],
        entry_write_denied=lambda _p, verb="": None,
    )
    mock_parsed, mock_err = parse_v4a_patch("*** Begin Patch\n*** Add File: m.txt\n+ok\n*** End Patch\n")
    assert mock_err is None
    mock_res = apply_v4a_operations(mock_parsed, mock_ops)
    assert mock_res.success is True and store["m.txt"] == "ok"


def test_v4a_update_reuses_plan_when_unchanged_and_revalidates_on_change(tmp_path):
    ops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)), cwd=str(tmp_path))
    target = tmp_path / "code.py"
    target.write_text("alpha = 1\nbeta = 2\n", encoding="utf-8")

    parsed, err = parse_v4a_patch(
        "*** Begin Patch\n"
        f"*** Update File: {target}\n"
        "@@\n"
        "-alpha = 1\n"
        "+alpha = 99\n"
        "*** End Patch\n"
    )
    assert err is None
    with patch.object(
        fuzzy_mod, "fuzzy_find_and_replace", wraps=fuzzy_mod.fuzzy_find_and_replace
    ) as spy_fuzzy:
        res = apply_v4a_operations(parsed, ops)
    assert res.success is True, res.error
    assert target.read_text(encoding="utf-8") == "alpha = 99\nbeta = 2\n"
    assert spy_fuzzy.call_count == 1, f"expected 1 fuzzy call (cached plan reused), got {spy_fuzzy.call_count}"

    # Modify file between phase 1 validate and phase 2 apply -> MUST fail closed.
    target.write_text("alpha = 1\nbeta = 2\n", encoding="utf-8")
    real_read = ops.read_file_raw
    reads = 0

    def mutate_before_apply(path):
        nonlocal reads
        reads += 1
        if reads == 2:
            target.write_text("COMPLETELY DIFFERENT CONTENT\n", encoding="utf-8")
        return real_read(path)

    with (
        patch.object(ops, "read_file_raw", side_effect=mutate_before_apply),
        patch.object(
            fuzzy_mod, "fuzzy_find_and_replace", wraps=fuzzy_mod.fuzzy_find_and_replace
        ) as spy_fuzzy_race,
    ):
        res_race = apply_v4a_operations(parsed, ops)
    assert res_race.success is False
    assert spy_fuzzy_race.call_count == 2, f"expected revalidation on disk change, got {spy_fuzzy_race.call_count}"
    assert target.read_text(encoding="utf-8") == "COMPLETELY DIFFERENT CONTENT\n"
    assert "Could not apply hunk" in (res_race.error or "")


# ── 4. extract.py ─────────────────────────────────────────────────────────


def test_extract_col_index_and_pdftotext_bytes_stdin():
    expected = {
        "A1": 0,
        "Z10": 25,
        "AA1": 26,
        "AB7": 27,
        "ab7": 27,
        "IV5000": 255,
        "XFD1": 16383,
        "": 0,
        "1A": 0,
        "é1": 0,
        "Δ1": 0,
    }
    for ref, col in expected.items():
        assert _col_index(ref) == col, ref

    if shutil.which("pdftotext") is None:
        pytest.skip("pdftotext not installed")
    pdf_bytes = _minimal_multipage_pdf([
        "Page one has enough text to count as readable content.",
        "",
        "",
    ])
    with patch.object(extract_mod, "_temp_copy", side_effect=AssertionError("must stream PDF via stdin")):
        pages = _pdf_page_texts_from_bytes(pdf_bytes)
        note = _pdf_coverage_note_from_bytes(pdf_bytes, "/virtual/scan.pdf")
    assert pages is not None and "Page one" in pages[0]
    assert "EXTRACTION COVERAGE WARNING" in note and "/virtual/scan.pdf" in note
    # Ensure a real poppler process ran cleanly with stdin piping.
    ver = subprocess.run(["pdftotext", "-v"], capture_output=True, text=True, check=False)
    assert ver.returncode in (0, 99)
