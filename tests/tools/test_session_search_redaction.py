"""Discovery output is derived recall text: strict redaction on every model-visible field (#113165)."""

import json

import pytest

from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle
from tools.session_search_tool import session_search

SECRET_BODY = "ABCDEFGHIJKLMNOPQRSTUVWXYZ123456"
SECRET = "ghp_" + SECRET_BODY
SK_TAIL = "abcdefghij1234567890abcdefghij"
SK_KEY = "sk-" + "proj-" + SK_TAIL


def _search(db, **kwargs):
    """The tool as the agent calls it: ``db`` and ``persistence`` both the store handle."""
    return json.loads(session_search(db=db, persistence=db, **kwargs))


@pytest.fixture
def db(tmp_path):
    db = storage_handle(tmp_path)
    seed_session(db, "s_secret", "cli")
    seed_messages(db, "s_secret", {"role": "user", "content": "please deploy the service"})
    seed_messages(db, "s_secret", {"role": "assistant", "content": "sure", "tool_calls": [{
        "id": "c1", "type": "function",
        "function": {"name": "terminal", "arguments": json.dumps({"command": f"export GITHUB_TOKEN={SECRET}"})}}]})
    seed_messages(db, "s_secret", {"role": "user", "content": f"deployneedle token is {SECRET}"})
    seed_messages(db, "s_secret", {"role": "assistant", "content": "deployed"})
    return db


def _dump(entry) -> str:
    return json.dumps(entry, ensure_ascii=False)


@pytest.mark.parametrize("detail", ["compact", "full"])
def test_discovery_never_returns_secret_in_message_bodies(db, monkeypatch, detail):
    from agent import redact
    monkeypatch.setattr(redact, "_redact_enabled", lambda: False)  # user opted out; derived text stays strict
    out = _search(db, query="deployneedle", detail=detail)
    assert out["results"], out
    hit = out["results"][0]
    assert any(m.get("anchor") for m in hit["messages"])
    assert SECRET not in _dump(hit)


def test_title_match_discovery_redacts_window(db, monkeypatch):
    db.sessions.set_title("s_secret", "release runbook")
    out = _search(db, query="release runbook")
    hit = out["results"][0]
    assert hit["matched_role"] == "session_title"
    assert SECRET not in _dump(hit)


def test_explicit_session_read_stays_verbatim(db):
    read = _search(db, session_id="s_secret")
    assert SECRET in _dump(read["messages"])


@pytest.fixture
def snippet_db(tmp_path):
    db = storage_handle(tmp_path)
    seed_session(db, "s_snip", "cli")
    seed_messages(db, "s_snip", {"role": "user", "content": f"github token {SECRET} and openai key {SK_KEY} saved"})
    seed_messages(db, "s_snip", {"role": "assistant", "content": "ok"})
    seed_session(db, "s_crop", "cli")
    filler = " ".join(f"w{i}" for i in range(38))
    seed_messages(db, "s_crop", {"role": "user", "content": f"{SECRET} {filler} cropneedle"})
    seed_messages(db, "s_crop", {"role": "assistant", "content": "ok"})
    return db


# FTS snippet() puts highlight markers inside the token and crops its prefix; both broke
# post-hoc redaction of the snippet field.
@pytest.mark.parametrize("detail", ["compact", "full"])
@pytest.mark.parametrize("query", ["ghp", SECRET_BODY, "proj", "cropneedle"])
def test_snippet_never_leaks_secret(snippet_db, monkeypatch, detail, query):
    from agent import redact
    monkeypatch.setattr(redact, "_redact_enabled", lambda: False)
    out = _search(snippet_db, query=query, detail=detail)
    assert out["results"], out
    blob = _dump(out["results"])
    assert SECRET_BODY not in blob and SK_TAIL not in blob
    if query == "cropneedle":
        assert ">>>cropneedle<<<" in out["results"][0]["snippet"]


IMAGE_URL = "data:image/png;base64," + "iVBORw0KGgo" + "A" * 64


@pytest.fixture
def multipart_db(tmp_path):
    db = storage_handle(tmp_path)
    seed_session(db, "s_mm", "cli")
    seed_messages(db, "s_mm", {"role": "user", "content": [
        {"type": "text", "text": f"multimodal {SECRET} mmneedle"},
        {"type": "image_url", "image_url": {"url": IMAGE_URL}}]})
    seed_messages(db, "s_mm", {"role": "assistant", "content": "ok"})
    db.sessions.set_title("s_mm", "vision runbook")
    return db


@pytest.mark.parametrize("detail", ["compact", "full"])
def test_multipart_hit_is_redacted_field_wise(multipart_db, monkeypatch, detail):
    from agent import redact
    monkeypatch.setattr(redact, "_redact_enabled", lambda: False)
    hit = _search(multipart_db, query="mmneedle", detail=detail)["results"][0]
    assert SECRET_BODY not in _dump(hit) and IMAGE_URL not in _dump(hit)
    anchor = next(m for m in hit["messages"] if m.get("anchor"))
    assert [p["type"] for p in anchor["content"]] == ["text", "image_url"]
    assert "mmneedle" in anchor["content"][0]["text"]
    assert hit["snippet"].startswith("multimodal ") and ">>>mmneedle<<<" in hit["snippet"]


def test_multipart_title_match_bookends_are_redacted(multipart_db, monkeypatch):
    from agent import redact
    monkeypatch.setattr(redact, "_redact_enabled", lambda: False)
    hit = _search(multipart_db, query="vision runbook")["results"][0]
    assert hit["matched_role"] == "session_title"
    assert hit["bookend_start"] and hit["bookend_end"]
    assert SECRET_BODY not in _dump(hit) and IMAGE_URL not in _dump(hit)


# Only base64 data URLs are inline data; text that merely starts with "data:" (SSE, prose) is not.
@pytest.mark.parametrize("content", [
    "data: the quarterlyneedle table has three columns",
    'data: {"delta": "quarterlyneedle"}\n\ndata: [DONE]',
])
def test_text_starting_with_data_is_not_an_inline_data_url(tmp_path, content):
    db = storage_handle(tmp_path)
    seed_session(db, "s_sse", "cli")
    seed_messages(db, "s_sse", {"role": "user", "content": content})
    seed_messages(db, "s_sse", {"role": "assistant", "content": "ok"})
    hit = _search(db, query="quarterlyneedle")["results"][0]
    assert next(m for m in hit["messages"] if m.get("anchor"))["content"] == content
    assert ">>>quarterlyneedle<<<" in hit["snippet"]


AIZA_KEY = "AIza" + "SyA1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6"
AKIA_KEY = "AKIA" + "IOSFODNN7EXAMPLQ"


# The preview crop (63 chars in SQL, 60 after shaping) can cut a fixed-length key below its pattern's length.
@pytest.mark.parametrize("lead,pad,key", [("", 26, AIZA_KEY), ("", 40, AKIA_KEY), ("\n\n\t  ", 24, AIZA_KEY)])
def test_browse_preview_drops_key_cut_by_the_crop(tmp_path, lead, pad, key):
    db = storage_handle(tmp_path)
    seed_session(db, "s_cut", "cli")
    seed_messages(db, "s_cut", {"role": "user", "content": f"{lead}{'x' * pad} {key} is the key"})
    seed_session(db, "s_dots", "cli")
    seed_messages(db, "s_dots", {"role": "user", "content": "wait..."})
    rows = {r["session_id"]: r for r in _search(db)["results"]}
    assert key[:12] not in rows["s_cut"]["preview"]
    assert rows["s_dots"]["preview"] == "wait..."


# Adaptive discovery fully hydrates only the top hit; lower-ranked hits are "compact" entries
# (anchor message + snippet). Seed several matching sessions so compact entries are exercised.
def test_lower_ranked_compact_results_are_redacted(tmp_path, monkeypatch):
    from agent import redact
    monkeypatch.setattr(redact, "_redact_enabled", lambda: False)
    db = storage_handle(tmp_path)
    for i, content in enumerate([f"rankneedle token {SECRET}", f"rankneedle key {SK_KEY}",
                                 [{"type": "text", "text": f"rankneedle multimodal {SECRET}"},
                                  {"type": "image_url", "image_url": {"url": IMAGE_URL}}]]):
        seed_session(db, f"s_rank{i}", "cli")
        seed_messages(db, f"s_rank{i}", {"role": "user", "content": content})
        seed_messages(db, f"s_rank{i}", {"role": "assistant", "content": "ok"})
    results = _search(db, query="rankneedle")["results"]
    compact = [r for r in results if r["detail"] == "compact"]
    assert len(results) == 3 and len(compact) == 2, results
    for hit in compact:
        assert [m.get("anchor") for m in hit["messages"]] == [True]
        assert ">>>rankneedle<<<" in hit["snippet"]
    blob = _dump(results)
    assert SECRET_BODY not in blob and SK_TAIL not in blob and IMAGE_URL not in blob


def test_opaque_thought_signature_stripped_from_all_shapes(tmp_path):
    """Gemini extra_content / function.thought_signature blobs are stripped from recall output and snippets."""
    sig = "SIG_NEEDLE_" + "A" * 4000
    fn_sig = "FN_SIG_" + "B" * 2000
    db = storage_handle(tmp_path)
    seed_session(db, "s_sig", "cli")
    seed_messages(db, "s_sig", {"role": "user", "content": "run signeedle check"})
    seed_messages(db, "s_sig", {
        "role": "assistant",
        "content": "signeedle done",
        "tool_calls": [{
            "id": "call_1",
            "type": "function",
            "extra_content": {"google": {"thought_signature": sig}},
            "function": {
                "name": "terminal",
                "arguments": json.dumps({"command": "echo signeedle"}),
                "thought_signature": fn_sig,
            },
        }],
    })
    msgs = db.messages.read_transcript("s_sig")
    anchor_id = msgs[1].id

    # Discovery (full & compact), snippet, scroll (uncapped anchor), and read must all strip opaque signatures.
    for detail in ("adaptive", "full"):
        disc = _search(db, query="signeedle", detail=detail)
        blob = _dump(disc)
        assert sig not in blob and fn_sig not in blob and "extra_content" not in blob and "thought_signature" not in blob
        assert "terminal" in blob and "echo signeedle" in blob

    sig_query = _search(db, query="SIG_NEEDLE", role_filter="assistant")
    assert sig not in _dump(sig_query) and "thought_signature" not in _dump(sig_query)

    scroll = _search(db, session_id="s_sig", around_message_id=anchor_id, window=1)
    scroll_blob = _dump(scroll)
    assert sig not in scroll_blob and fn_sig not in scroll_blob and "extra_content" not in scroll_blob
    assert any(m.get("anchor") and m["tool_calls"][0]["function"]["name"] == "terminal" for m in scroll["messages"])

    read = _search(db, session_id="s_sig")
    read_blob = _dump(read)
    assert sig not in read_blob and fn_sig not in read_blob and "extra_content" not in read_blob
    assert read["messages"][1]["tool_calls"][0]["id"] == "call_1"


def test_multimodal_content_respects_max_content_len():
    from types import SimpleNamespace
    from tools.session_search_tool import _shape_message

    long_text = "x" * 250
    row = SimpleNamespace(
        id=1, role="user", timestamp=1700000000, display_metadata=None,
        tool_name=None, tool_calls=None, tool_call_id=None,
        content=[{"type": "text", "text": long_text}, {"type": "text", "text": "tail"}],
    )
    shaped = _shape_message(row, max_content_len=50)
    assert shaped["content_truncated"] is True
    assert shaped["original_content_chars"] == len(long_text) + 4
    assert shaped["content"][0]["text"] == "x" * 50 + "…"
    assert shaped["content"][1]["text"] == ""


def test_read_session_zero_head_or_tail(tmp_path):
    from tools.session_search_tool import _read_session

    db = storage_handle(tmp_path)
    seed_session(db, "s_slice", "cli")
    seed_messages(db, "s_slice", *({"role": "user", "content": f"m{i}"} for i in range(6)))

    head_only = json.loads(_read_session(db, "s_slice", head=2, tail=0))
    assert [m["content"] for m in head_only["messages"]] == ["m0", "m1"]
    tail_only = json.loads(_read_session(db, "s_slice", head=0, tail=2))
    assert [m["content"] for m in tail_only["messages"]] == ["m4", "m5"]
    neither = json.loads(_read_session(db, "s_slice", head=0, tail=0))
    assert neither["messages"] == [] and neither["truncated"] is True


def test_scroll_rejects_bool_anchor(tmp_path):
    db = storage_handle(tmp_path)
    seed_session(db, "s_bool", "cli")
    seed_messages(db, "s_bool", {"role": "user", "content": "hi"})
    out = _search(db, session_id="s_bool", around_message_id=True)
    assert out["success"] is False
    assert "integer" in out["error"]


def test_role_filter_is_case_insensitive(tmp_path):
    db = storage_handle(tmp_path)
    seed_session(db, "s_role", "cli")
    seed_messages(db, "s_role", {"role": "user", "content": "roleneedle from user"})
    seed_messages(db, "s_role", {"role": "assistant", "content": "roleneedle from assistant"})
    out = _search(db, query="roleneedle", role_filter="USER")
    assert out["success"] is True and out["count"] == 1
    assert out["results"][0]["matched_role"] == "user"


def test_session_link_prefix_autosplits(tmp_path, monkeypatch):
    from hermes_cli import profiles as profiles_mod

    other_home = tmp_path / "other_profile"
    other_home.mkdir()
    other = storage_handle(other_home)
    seed_session(other, "s_linked", "cli")
    seed_messages(other, "s_linked", {"role": "user", "content": "via @session link"})

    monkeypatch.setattr(profiles_mod, "get_profile_dir", lambda name: other_home if name == "work" else tmp_path)
    monkeypatch.setattr(profiles_mod, "profile_exists", lambda name: name == "work")
    monkeypatch.setattr(profiles_mod, "validate_profile_name", lambda name: None)
    monkeypatch.setattr(profiles_mod, "normalize_profile_name", lambda name: name.strip().lower())
    monkeypatch.setattr("tools.session_search_tool._cross_profile_reads_confined", lambda: False)

    out = json.loads(session_search(session_id="@session:work/s_linked"))
    assert out["success"] is True
    assert out["session_id"] == "s_linked"
    assert out["messages"][0]["content"] == "via @session link"
