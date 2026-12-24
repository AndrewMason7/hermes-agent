"""Regression tests for skill tools hardening fixes."""

from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest

from tools import skill_manager_batch as smb
from tools import skill_manager_guards as smg
from tools import skill_manager_tool as smt
from tools import skill_provenance as sp
from tools import skill_usage as su
from tools import skills_tool as st
from tools import skills_tool_plugin as stp
from tools import skills_tool_setup as sts


def _make_skill(home: Path, rel: str, name: str, desc: str = "Valid description.") -> Path:
    sk = home / "skills" / rel
    sk.mkdir(parents=True, exist_ok=True)
    (sk / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {desc}\n---\nBody content.\n",
        encoding="utf-8",
    )
    return sk


def test_remove_file_refuses_root_skill_md_even_for_essential_skill(tmp_path):
    sk = _make_skill(tmp_path, "autonomous-ai-agents/hermes-agent", "hermes-agent", "Core manual.")
    with patch.dict(os.environ, {"HERMES_HOME": str(tmp_path)}), \
         patch.object(st, "SKILLS_DIR", tmp_path / "skills"):
        res = json.loads(smt.skill_manage(action="remove_file", name="hermes-agent", file_path="SKILL.md"))
    assert res["success"] is False
    assert "action='delete'" in res["error"]
    assert (sk / "SKILL.md").exists()


def test_write_file_validates_frontmatter_and_blocks_nested_skill_md(tmp_path):
    sk = _make_skill(tmp_path, "my-skill", "my-skill")
    with patch.dict(os.environ, {"HERMES_HOME": str(tmp_path)}), \
         patch.object(st, "SKILLS_DIR", tmp_path / "skills"):
        bad = json.loads(smt.skill_manage(
            action="write_file", name="my-skill", file_path="SKILL.md", file_content="NO FRONTMATTER"))
        nested = json.loads(smt.skill_manage(
            action="write_file", name="my-skill", file_path="phantom/SKILL.md", file_content="nested"))
        good = json.loads(smt.skill_manage(
            action="write_file", name="my-skill", file_path="SKILL.md",
            file_content="---\nname: my-skill\ndescription: Valid.\n---\nUpdated body.\n"))
    assert bad["success"] is False
    assert nested["success"] is False
    assert not (sk / "phantom" / "SKILL.md").exists()
    assert good["success"] is True


def test_delete_categorized_name_enforces_essential_and_pinned_guards(tmp_path):
    ess = _make_skill(tmp_path, "autonomous-ai-agents/hermes-agent", "hermes-agent", "Core manual.")
    pinned = _make_skill(tmp_path, "devops/my-pinned", "my-pinned", "Pinned skill.")
    (tmp_path / "skills" / ".usage.json").write_text(
        json.dumps({"my-pinned": {"pinned": True}}), encoding="utf-8")
    with patch.dict(os.environ, {"HERMES_HOME": str(tmp_path)}), \
         patch.object(st, "SKILLS_DIR", tmp_path / "skills"):
        ess_res = json.loads(smt.skill_manage(action="delete", name="autonomous-ai-agents/hermes-agent"))
        pin_res = json.loads(smt.skill_manage(action="delete", name="devops/my-pinned"))
    assert ess_res["success"] is False and "essential" in ess_res["error"].lower()
    assert pin_res["success"] is False and "pinned" in pin_res["error"].lower()
    assert ess.exists() and pinned.exists()


def test_background_review_delete_guard_canonicalizes_category_name(tmp_path):
    sk = _make_skill(tmp_path, "devops/bundled-like", "bundled-like", "Bundled.")
    (tmp_path / "skills" / ".bundled_manifest").write_text("bundled-like:deadbeef\n", encoding="utf-8")
    (tmp_path / "skills" / ".usage.json").write_text(
        json.dumps({"bundled-like": {"created_by": "agent", "pinned": True}}), encoding="utf-8")
    tok = sp.set_current_write_origin(sp.BACKGROUND_REVIEW)
    try:
        with patch.dict(os.environ, {"HERMES_HOME": str(tmp_path)}), \
             patch.object(st, "SKILLS_DIR", tmp_path / "skills"):
            res = smg._background_review_delete_guard("devops/bundled-like", sk)
    finally:
        sp.reset_current_write_origin(tok)
    assert res is not None and "pinned" in res["error"].lower()


@pytest.mark.parametrize("bad_name", ["my-skill\n", "my-skill\r"])
def test_validate_name_and_category_reject_newlines(bad_name):
    assert smt._validate_name(bad_name) is not None
    assert smt._validate_category(bad_name) is not None


@pytest.mark.parametrize("bad_content", [
    "---\nname: null\ndescription: null\n---\nBody\n",
    "---\nname: ''\ndescription: ''\n---\nBody\n",
    "---\nname: ok\ndescription: [a, b]\n---\nBody\n",
    "---foo: bar\nname: ok\ndescription: ok\n---\nBody\n",
])
def test_validate_frontmatter_rejects_non_string_empty_and_malformed_opener(bad_content):
    assert smt._validate_frontmatter(bad_content) is not None


def test_validate_frontmatter_still_accepts_crlf_and_bom():
    assert smt._validate_frontmatter("\ufeff---\r\nname: ok\r\ndescription: Fine.\r\n---\r\nBody\r\n") is None


def test_invalid_utf8_patch_returns_json_error_without_crashing(tmp_path):
    sk = tmp_path / "skills" / "win1252-skill"
    sk.mkdir(parents=True)
    raw = b"---\nname: win1252-skill\ndescription: Test.\n---\nHello \x93world\x94\n"
    (sk / "SKILL.md").write_bytes(raw)
    with patch.dict(os.environ, {"HERMES_HOME": str(tmp_path)}), \
         patch.object(st, "SKILLS_DIR", tmp_path / "skills"):
        res = json.loads(smt.skill_manage(action="patch", name="win1252-skill", old_string="Hello", new_string="Hi"))
    assert res["success"] is False
    assert "utf-8" in res["error"].lower()
    assert (sk / "SKILL.md").read_bytes() == raw


def test_serve_skill_file_reports_binary_files(tmp_path):
    sk = _make_skill(tmp_path, "bin-skill", "bin-skill", "Binary test.")
    (sk / "assets").mkdir()
    (sk / "assets" / "tiny.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\xff\xfe")
    res = json.loads(stp._serve_skill_file(sk, "assets/tiny.png", "bin-skill"))
    assert res["success"] is True
    assert res["is_binary"] is True
    assert "[Binary file: tiny.png" in res["content"]


def test_catalog_keeps_non_string_frontmatter_scalars_and_preserves_list_description(tmp_path):
    _make_skill(tmp_path, "int-name", "123", "Valid desc.")
    _make_skill(tmp_path, "int-desc", "int-desc", "42")
    sk_null = tmp_path / "skills" / "null-desc"
    sk_null.mkdir(parents=True)
    (sk_null / "SKILL.md").write_text("---\nname: null-desc\ndescription: null\n---\n", encoding="utf-8")
    _make_skill(tmp_path, "list-desc", "list-desc", "[initial]")
    st.clear_skills_cache()
    with patch.dict(os.environ, {"HERMES_HOME": str(tmp_path)}), \
         patch.object(st, "SKILLS_DIR", tmp_path / "skills"):
        skills = {s["name"]: s for s in st.find_all_skills()}
    assert {"123", "int-desc", "null-desc", "list-desc"} <= set(skills)
    assert skills["int-desc"]["description"] == "42"
    assert skills["null-desc"]["description"] == ""
    assert skills["list-desc"]["description"] == ["initial"]


def test_batch_clobber_guard_normalizes_backslashes_and_nested_skill_md():
    ops_bs = [
        {"action": "patch", "name": "s", "file_path": "references/a.md", "old_string": "x", "new_string": "y"},
        {"action": "write_file", "name": "s", "file_path": "references\\a.md", "file_content": "clobber"},
    ]
    ops_nest = [
        {"action": "patch", "name": "s", "old_string": "x", "new_string": "y"},
        {"action": "write_file", "name": "s", "file_path": "s/SKILL.md", "file_content": "clobber"},
    ]
    _, err_bs = smb._validate_batch_ops(ops_bs, None, lambda m, **kw: json.dumps({"error": m}), smt)
    _, err_nest = smb._validate_batch_ops(ops_nest, None, lambda m, **kw: json.dumps({"error": m}), smt)
    assert err_bs is not None
    assert err_nest is not None


def test_non_string_args_return_errors_instead_of_crashing(tmp_path):
    _make_skill(tmp_path, "ok-skill", "ok-skill")
    with patch.dict(os.environ, {"HERMES_HOME": str(tmp_path)}), \
         patch.object(st, "SKILLS_DIR", tmp_path / "skills"):
        r_action = json.loads(smt.skill_manage(action=123, name="ok-skill"))  # type: ignore[arg-type]
        r_name = json.loads(smt.skill_manage(action="patch", name=123, old_string="a", new_string="b"))  # type: ignore[arg-type]
        r_content = json.loads(smt.skill_manage(
            action="write_file", name="ok-skill", file_path="references/a.md", file_content=123))  # type: ignore[arg-type]
        r_path = json.loads(smt.skill_manage(
            action="write_file", name="ok-skill", file_path=123, file_content="hi"))  # type: ignore[arg-type]
    assert r_action["success"] is False
    assert r_name["success"] is False
    assert r_content["success"] is False
    assert r_path["success"] is False
    assert sts._get_required_environment_variables({"prerequisites": {"env_vars": 123}}) == []


def test_usage_telemetry_uses_canonical_dir_name_for_categorized_path(tmp_path):
    _make_skill(tmp_path, "devops/tool-a", "tool-a", "Tool A.")
    (tmp_path / "skills" / ".usage.json").write_text(
        json.dumps({"tool-a": {"patch_count": 0, "pinned": False}}), encoding="utf-8")
    with patch.dict(os.environ, {"HERMES_HOME": str(tmp_path)}), \
         patch.object(st, "SKILLS_DIR", tmp_path / "skills"):
        smt.skill_manage(action="patch", name="devops/tool-a", old_string="Body content.", new_string="New body.")
        after_patch = su.load_usage()
        smt.skill_manage(action="delete", name="devops/tool-a")
        after_delete = su.load_usage()
    assert list(after_patch) == ["tool-a"]
    assert after_patch["tool-a"]["patch_count"] == 1
    assert after_delete == {}


@pytest.mark.parametrize("blank", ["", "   ", "\t\n"])
def test_skill_lookup_path_error_rejects_blank_names(blank):
    assert st.skill_lookup_path_error(blank) is not None
