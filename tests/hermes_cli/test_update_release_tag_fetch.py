"""A stable update names the checkout by the release it moved to (#143656).

The checkout's version is the newest release tag merged into HEAD. A stable update
fetched the release commit with ``--no-tags``, so HEAD sat on vX.Y.Z while /health,
the install stamp and the receipt still named the previous release.
"""

import subprocess
import sys
from types import SimpleNamespace

import pytest

from hermes_cli import update_cmd_check
from hermes_cli.source_releases import SourceTarget
from hermes_cli.version_info import _git_version_info


def _git(cwd, *args):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
                          cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def test_stable_update_fetch_brings_the_release_tag(tmp_path, monkeypatch):
    origin, checkout = tmp_path / "origin", tmp_path / "checkout"
    origin.mkdir()
    _git(origin, "init", "-q", "-b", "main")
    (origin / "f").write_text("1")
    _git(origin, "add", "f")
    _git(origin, "commit", "-qm", "one")
    _git(origin, "tag", "v0.22.2")
    _git(tmp_path, "clone", "-q", str(origin), str(checkout))
    (origin / "f").write_text("2")
    _git(origin, "commit", "-qam", "two")
    _git(origin, "tag", "v0.22.3")
    release = _git(origin, "rev-parse", "HEAD")

    monkeypatch.setattr(update_cmd_check, "_uc", lambda: SimpleNamespace(
        _m=lambda: SimpleNamespace(PROJECT_ROOT=checkout), _update_run_channel=lambda _a: "stable"))
    monkeypatch.setattr("hermes_cli.source_releases.resolve_source_target", lambda *a, **k: SourceTarget(
        "stable", "stable", "NousResearch/hermes-agent", commit=release, version="0.22.3"))
    monkeypatch.setattr("hermes_cli.config.require_readable_config_before_write", lambda _p: {})
    request = {"home": str(tmp_path)}
    target_ref, _sha, _is_head, _repo = update_cmd_check.select_apply_target(
        SimpleNamespace(branch=None), "main", request, git_cmd=["git"], stop=lambda: None)

    _git(checkout, "fetch", "--no-tags", "origin", target_ref)
    update_cmd_check.fetch_release_tag(["git"], checkout, request)
    _git(checkout, "merge", "-q", "--ff-only", release)

    info = _git_version_info(checkout)
    assert (info.commit, info.base_version, info.display_version) == (release, "0.22.3", "0.22.3")


@pytest.mark.parametrize("git_cmd", [["git"], [sys.executable + "-missing-git"]])
def test_an_unfetchable_release_tag_is_reported_never_fatal(tmp_path, capsys, git_cmd):
    """Best effort means the update goes on, but not silently: without the tag every version
    reader keeps naming the previous release. A git that cannot even run (missing binary, a
    custody refusal: both OSErrors) is the same non-fatal miss, not a crash of the update."""
    _git(tmp_path, "init", "-q", "-b", "main")  # no origin: the fetch itself fails

    update_cmd_check.fetch_release_tag(git_cmd, tmp_path, {"release_tag": "v9.9.9"})

    assert "Could not fetch the v9.9.9 tag" in capsys.readouterr().out


def test_fetch_upstream_release_tags_only_fetches_missing_stable_semver(tmp_path, capsys):
    upstream, origin, checkout = tmp_path / "upstream", tmp_path / "origin", tmp_path / "checkout"
    upstream.mkdir()
    _git(upstream, "init", "-q", "-b", "main")
    (upstream / "f").write_text("1")
    _git(upstream, "add", "f")
    _git(upstream, "commit", "-qm", "base")
    _git(upstream, "tag", "v1.0.7")
    _git(tmp_path, "clone", "-q", str(upstream), str(origin))
    _git(tmp_path, "clone", "-q", str(origin), str(checkout))
    _git(checkout, "remote", "add", "upstream", str(upstream))

    # Add a real SemVer release tag plus noisy non-SemVer / CalVer / RC / canary tags upstream.
    (upstream / "f").write_text("2")
    _git(upstream, "commit", "-qam", "next")
    for noisy in (
        "v1.0.8",
        "v1.0.9-rc.1",
        "v2026.9.24",
        "v0.23.1+canary.20261111T064456Z",
        "rc.1-v1.0.8",
        "abandoned-rc.1-v1.0.8",
        "canary.20261221T065238Z-v1.0.8",
        "premerge-oh-god",
    ):
        _git(upstream, "tag", noisy)

    # Also prove create-only: move v1.0.7 upstream after checkout already has it.
    old_v107 = _git(checkout, "rev-parse", "refs/tags/v1.0.7")
    _git(upstream, "tag", "-f", "v1.0.7", "HEAD")

    fetched = update_cmd_check.fetch_upstream_release_tags(["git"], checkout)
    assert fetched == ["v1.0.8"]
    assert "Fetched 1 upstream release tag(s): v1.0.8" in capsys.readouterr().out
    local_tags = set(_git(checkout, "tag", "-l").splitlines())
    assert local_tags == {"v1.0.7", "v1.0.8"}
    assert _git(checkout, "rev-parse", "refs/tags/v1.0.7") == old_v107

    # Second run is a clean no-op.
    assert update_cmd_check.fetch_upstream_release_tags(["git"], checkout) == []


def test_fetch_upstream_release_tags_skips_without_upstream_and_survives_failures(tmp_path, capsys):
    _git(tmp_path, "init", "-q", "-b", "main")
    assert update_cmd_check.fetch_upstream_release_tags(["git"], tmp_path) == []

    _git(tmp_path, "remote", "add", "upstream", str(tmp_path / "does-not-exist"))
    assert update_cmd_check.fetch_upstream_release_tags(["git"], tmp_path) == []
    assert "Could not check upstream release tags" in capsys.readouterr().out

    assert update_cmd_check.fetch_upstream_release_tags([sys.executable + "-missing-git"], tmp_path) == []
    assert "Could not sync upstream release tags" in capsys.readouterr().out


def test_configured_update_branch_and_precedence(tmp_path, monkeypatch, capsys):
    from hermes_cli.update_channel import configured_update_branch, install_id

    iid = install_id(tmp_path)
    assert configured_update_branch({}, tmp_path) is None
    assert configured_update_branch({"update": {"installs": {iid: {"branch": "   "}}}}, tmp_path) is None
    assert configured_update_branch({"update": {"installs": {iid: {"branch": 123}}}}, tmp_path) is None
    cfg = {"update": {"installs": {iid: {"path": str(tmp_path), "channel": "main", "branch": "andrew/live"}}}}
    assert configured_update_branch(cfg, tmp_path) == "andrew/live"

    monkeypatch.setattr(update_cmd_check, "_uc", lambda: SimpleNamespace(
        _m=lambda: SimpleNamespace(PROJECT_ROOT=tmp_path), _update_run_channel=lambda _a: "main"))
    monkeypatch.setattr("hermes_cli.config.require_readable_config_before_write", lambda _p: cfg)

    # Bare update uses configured branch.
    req = {"home": str(tmp_path), "branch": "main"}
    target_ref, sha, is_head, repo = update_cmd_check.select_apply_target(
        SimpleNamespace(branch=None, channel=None), "main", req, git_cmd=["git"], stop=lambda: None)
    assert (target_ref, sha, is_head, repo) == ("origin/andrew/live", None, False, None)
    assert req["branch"] == "andrew/live"
    assert "Update branch (from config): andrew/live" in capsys.readouterr().out

    # Explicit --branch overrides config branch.
    req2 = {"home": str(tmp_path), "branch": "other"}
    t2 = update_cmd_check.select_apply_target(
        SimpleNamespace(branch="other", channel=None), "other", req2, git_cmd=["git"], stop=lambda: None)
    assert t2 == ("origin/other", None, False, None)

    # Explicit --channel bypasses config branch.
    monkeypatch.setattr("hermes_cli.source_releases.resolve_source_target", lambda *a, **k: SourceTarget(
        "stable", "stable", "NousResearch/hermes-agent", commit="abc123", version="1.0.8"))
    req3 = {"home": str(tmp_path), "branch": "main"}
    t3 = update_cmd_check.select_apply_target(
        SimpleNamespace(branch=None, channel="stable"), "main", req3, git_cmd=["git"], stop=lambda: None)
    assert t3[0] == "abc123"

    # --check helper follows the same precedence.
    from hermes_cli.update_channel import resolve_update_check_branch
    assert resolve_update_check_branch(SimpleNamespace(branch=None, channel=None), tmp_path, "main") == ("andrew/live", True)
    assert resolve_update_check_branch(SimpleNamespace(branch="other", channel=None), tmp_path, "other") == ("other", True)
    assert resolve_update_check_branch(SimpleNamespace(branch=None, channel="stable"), tmp_path, "main") == ("main", False)
