"""Regression tests for file-tools, search, patch, PDF redaction, and skill-guard audit fixes."""
from __future__ import annotations

import base64
import json
import os
import shutil
import sys
import zlib
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from terminal_backends.local import LocalEnvironment
from tools.builtin.files import guards, native
from tools.builtin.files.operations import ShellFileOperations
from tools.builtin.files.v4a import apply_v4a_operations, parse_v4a_patch
from tools.pdf_redaction import pdf_has_redacted_text, pdf_redaction_scan


def test_v4a_moved_from_cleared_after_delete_and_add(tmp_path):
    """Moving a read-only file, deleting the dest, adding a fresh file, and updating it must succeed."""
    ro = tmp_path / "ro.txt"
    ro.write_text("original\n", encoding="utf-8")
    os.chmod(ro, 0o444)
    try:
        ops_runner = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)), cwd=str(tmp_path))
        patch_text = (
            "*** Begin Patch\n"
            "*** Move File: ro.txt -> tmp.txt\n"
            "*** Delete File: tmp.txt\n"
            "*** Add File: tmp.txt\n"
            "+fresh\n"
            "*** Update File: tmp.txt\n"
            "-fresh\n"
            "+updated\n"
            "*** End Patch\n"
        )
        ops, err = parse_v4a_patch(patch_text)
        assert err is None
        res = apply_v4a_operations(ops, ops_runner)
        assert res.success, res.error
        assert (tmp_path / "tmp.txt").read_text(encoding="utf-8") == "updated"
        assert not ro.exists()
    finally:
        if ro.exists():
            os.chmod(ro, 0o644)


def test_cursor_rule_name_matches_nested_mdc_paths():
    assert guards._cursor_rule_name(".cursor/rules/foo.mdc") == "foo.mdc"
    assert guards._cursor_rule_name("/repo/.cursor/rules/backend/auth.mdc") == "backend/auth.mdc"
    assert guards._cursor_rule_name("C:\\repo\\.cursor\\rules\\sub\\deep\\bar.mdc") == "sub/deep/bar.mdc"
    assert guards._cursor_rule_name("/repo/docs/rules/foo.mdc") is None
    assert guards._cursor_rule_name("/repo/.cursor/rules/readme.md") is None


def test_native_atomic_write_checks_dir_readonly_and_exports_is_read_only(tmp_path):
    assert "is_read_only" in native.__all__

    d = tmp_path / "adir"
    d.mkdir()
    err = native.atomic_write(str(d), b"hello")
    assert err is not None and native.DIRECTORY_TARGET_ERROR in err

    ro = tmp_path / "ro.txt"
    ro.write_bytes(b"old")
    os.chmod(ro, 0o444)
    try:
        assert native.is_read_only(str(ro)) is True
        err = native.atomic_write(str(ro), b"new")
        assert err is not None and "Permission denied" in err
        assert ro.read_bytes() == b"old"
    finally:
        os.chmod(ro, 0o644)

    fresh = tmp_path / "fresh.txt"
    assert native.atomic_write(str(fresh), b"created") is None
    assert fresh.read_bytes() == b"created"


def test_patch_replace_skips_redundant_verify_when_write_verified(tmp_path):
    target = tmp_path / "sample.py"
    target.write_text("alpha = 1\nbeta = 2\n", encoding="utf-8")
    ops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)), cwd=str(tmp_path))
    with patch.object(ops, "_verify_patch_persisted", side_effect=AssertionError("redundant re-read")):
        res = ops.patch_replace(str(target), "alpha = 1", "alpha = 42")
    assert res.success, res.error
    assert target.read_text(encoding="utf-8") == "alpha = 42\nbeta = 2\n"


def test_read_file_bytes_uses_native_path_on_darwin(tmp_path):
    if sys.platform not in ("linux", "darwin"):
        pytest.skip("POSIX native read_file_bytes test")
    blob = tmp_path / "data.bin"
    payload = b"hello binary world\x00\xff"
    blob.write_bytes(payload)
    ops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)), cwd=str(tmp_path))
    with patch.object(ops, "_read_exact_shell", side_effect=AssertionError("should use native read_capped")):
        res = ops.read_file_bytes(str(blob), max_bytes=1024)
    assert res.error is None
    assert base64.b64decode(res.base64_content) == payload


def test_searcher_caches_grep_null_capability_and_windows_long_lines_once(tmp_path):
    long_file = tmp_path / "big.txt"
    line1 = "a" * 600 + "NEEDLE_ONE" + "b" * 100
    line2 = "c" * 600 + "NEEDLE_TWO" + "d" * 100
    long_file.write_text(f"{line1}\n{line2}\n", encoding="utf-8")

    ops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)), cwd=str(tmp_path))
    searcher = ops.searcher

    calls = 0
    orig_run = searcher.shell.run

    def _counting_run(cmd, *a, **kw):
        nonlocal calls
        if "grep -q --null" in cmd:
            calls += 1
        return orig_run(cmd, *a, **kw)

    with patch.object(searcher.shell, "run", side_effect=_counting_run):
        _ = searcher._grep_cmd(["grep", "-rnHE"], "NEEDLE", "content", 0)
        _ = searcher._grep_cmd(["grep", "-rnHE"], "NEEDLE", "content", 0)
    assert calls == 1

    # Verify grep-fallback _window_long_matches finds both long lines in a single scan
    res = searcher._search_with_grep("NEEDLE_", str(long_file), None, 50, 0, "content", 0)
    searcher._window_long_matches(res, "NEEDLE_", rg_executable="")
    assert len(res.matches) == 2
    assert "NEEDLE_ONE" in res.matches[0].content
    assert "NEEDLE_TWO" in res.matches[1].content


def test_window_long_matches_rg_immune_to_ripgreprc_with_filename(tmp_path, monkeypatch):
    if shutil.which("rg") is None:
        pytest.skip("rg not installed")
    cfg = tmp_path / "rc"
    cfg.write_text("--with-filename\n--color=always\n", encoding="utf-8")
    monkeypatch.setenv("RIPGREP_CONFIG_PATH", str(cfg))

    f = tmp_path / "min.js"
    f.write_text("x" * 700 + "TARGET_TOKEN" + "y" * 200 + "\n", encoding="utf-8")
    ops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)), cwd=str(tmp_path))
    res = ops.search("TARGET_TOKEN", path=str(tmp_path), target="content")
    assert res.error is None and res.total_count == 1
    assert "TARGET_TOKEN" in res.matches[0].content


def test_pdf_redaction_flate_image_fast_path_and_fail_closed():
    # Valid FlateDecode /Subtype /Image with /Width, /Height, /ColorSpace skips text scanning of pixels
    raw_pixels = b"(SECRET_TOKEN_XYZ)" + bytes(range(256)) * 200
    comp = zlib.compress(raw_pixels, level=1)
    valid_img_pdf = (
        b"%PDF-1.4\n1 0 obj\n"
        b"<< /Type /XObject /Subtype /Image /Width 100 /Height 100 /ColorSpace /DeviceRGB "
        b"/BitsPerComponent 8 /Filter /FlateDecode /Length " + str(len(comp)).encode() + b" >>\n"
        b"stream\n" + comp + b"\nendstream\nendobj\n%%EOF\n"
    )
    redactor = lambda t: t.replace("SECRET_TOKEN_XYZ", "[REDACTED]")
    assert pdf_has_redacted_text(valid_img_pdf, redactor) is False

    # Missing /ColorSpace must NOT skip text scanning (fail-closed / scans buffer)
    missing_cs_pdf = (
        b"%PDF-1.4\n1 0 obj\n"
        b"<< /Type /XObject /Subtype /Image /Width 100 /Height 100 "
        b"/Filter /FlateDecode /Length " + str(len(comp)).encode() + b" >>\n"
        b"stream\n" + comp + b"\nendstream\nendobj\n%%EOF\n"
    )
    assert pdf_has_redacted_text(missing_cs_pdf, redactor) is True

    # Embedded PDF object marker inside FlateDecode image must fail closed
    smuggled = zlib.compress(b"1 0 obj\n(hello)\nendobj\n", level=1)
    smuggled_img_pdf = (
        b"%PDF-1.4\n1 0 obj\n"
        b"<< /Type /XObject /Subtype /Image /Width 10 /Height 10 /ColorSpace /DeviceRGB "
        b"/Filter /FlateDecode /Length " + str(len(smuggled)).encode() + b" >>\n"
        b"stream\n" + smuggled + b"\nendstream\nendobj\n%%EOF\n"
    )
    assert pdf_has_redacted_text(smuggled_img_pdf, lambda t: t) is True


def test_pdf_redaction_scan_reuses_layer_a_text_on_fallback(tmp_path):
    from tools.builtin.files import tool as file_tool

    pdf_path = tmp_path / "secret.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\n%%EOF\n")

    with (
        patch("tools.pdf_redaction._extract_pdf_text_with_status", return_value=("ok", "Token: ghp_1234567890abcdef1234567890abcdef1234")),
        patch("tools.builtin.files.tool._native_pdf_route_enabled", return_value=True),
        patch("tools.builtin.files.extract.extract_document_bytes", side_effect=AssertionError("should reuse Layer A text")),
    ):
        raw_out = file_tool._read_extracted_document(str(pdf_path), pdf_path, offset=1, limit=50, task_id="default")
    assert isinstance(raw_out, str)
    parsed = json.loads(raw_out)
    assert parsed.get("extracted_document") is True
    assert "ghp_1234567890abcdef1234567890abcdef1234" not in parsed["content"]


def test_pin_staged_targets_handles_malformed_batch_op_without_action(tmp_path):
    from tools import skill_manager_guards as smg

    skill_dir = tmp_path / "demo"
    skill_dir.mkdir()
    skill_md = skill_dir / "SKILL.md"
    skill_md.write_text("---\nname: demo\ndescription: x\n---\nbody\n", encoding="utf-8")

    with (
        patch("tools.skill_manager_tool._find_skill", return_value={"path": skill_dir}),
        patch.object(smg, "_is_background_review", return_value=True),
    ):
        smg._reset_background_review_read_marks()
        smg.mark_background_review_skill_read(skill_md, digest="old-digest")
        payload = {"action": "batch", "operations": [{"name": "demo"}]}
        # Must not raise KeyError on missing op["action"]
        refusal = smg.pin_staged_targets(payload)
        assert refusal is not None and refusal["success"] is False
