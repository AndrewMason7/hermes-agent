"""Equivalence, cache-invalidation, and performance tests for file_safety & redact pre-gates."""

from __future__ import annotations

import base64
import time
from pathlib import Path
from unittest.mock import patch

import pytest

import agent.file_safety as fs
from agent import redact
import agent.redact_headers as rh


def _make_discord_token(snowflake: str = "123456789012345678") -> str:
    head = base64.urlsafe_b64encode(snowflake.encode("ascii")).decode("ascii").rstrip("=")
    return f"{head}.AbCdEf.0123456789abcdefghijklmnopqrstuvwxyz"


# ---------------------------------------------------------------------------
# 1. Header credential pre-gate (agent/redact_headers.py)
# ---------------------------------------------------------------------------


def test_secret_header_gate_covers_all_names_and_cookies():
    for name in (*rh.SECRET_HEADER_NAME_LIST, "Cookie", "Set-Cookie"):
        assert rh._SECRET_HEADER_GATE_RE.search(name), f"gate missed {name}"
        assert rh._SECRET_HEADER_GATE_RE.search(name.swapcase()), f"gate missed case variant {name}"


@pytest.mark.parametrize(
    "header_name",
    [*rh.SECRET_HEADER_NAME_LIST, "x-API-key", "ApIkEy", "X-Auth-Token"],
)
def test_header_pregate_masks_secret_headers_all_forms(header_name):
    secret = "opaqueHeaderSecretVal99"
    samples = [
        f"{header_name}: {secret}",
        f'curl -H "{header_name}: {secret}" https://example.com',
        f"curl -H '{header_name}: {secret}' https://example.com",
        f"curl -H {header_name}:{secret} https://example.com",
        f"request failed with {header_name}: {secret} in logs",
    ]
    for sample in samples:
        out = rh.redact_header_credentials(sample)
        assert secret not in out, f"leaked in {sample!r} -> {out!r}"
        assert "***" in out


@pytest.mark.parametrize("header_name", ["Cookie", "Set-Cookie", "cOoKiE", "sEt-CoOkIe"])
def test_header_pregate_masks_cookie_headers_all_forms(header_name):
    val = "session_id=deadbeefcafebabe999"
    samples = [
        f"{header_name}: {val}",
        f'curl -H "{header_name}: {val}" https://example.com',
        f"curl -H '{header_name}: {val}' https://example.com",
        f"curl -H {header_name}:{val} https://example.com",
        f"log line {header_name}: {val} done",
    ]
    for sample in samples:
        out = rh.redact_header_credentials(sample)
        assert "deadbeefcafebabe999" not in out, f"leaked in {sample!r} -> {out!r}"
        assert "***" in out


def test_header_pregate_fast_returns_clean_text_and_handles_unicode():
    clean = "Content-Type: application/json\nUser-Agent: hermes/1.0\nAccept: */*"
    assert rh.redact_header_credentials(clean) is clean
    # Non-ASCII path exercises _SECRET_HEADER_GATE_RE fallback without false negatives.
    unicode_clean = "café: résumé — no credentials here"
    assert rh.redact_header_credentials(unicode_clean) is unicode_clean
    unicode_secret = "café x-api-key: superOpaqueSecret123456"
    out = rh.redact_header_credentials(unicode_secret)
    assert "superOpaqueSecret123456" not in out
    assert "***" in out
    # Kelvin sign U+212A folds to 'k' under IGNORECASE.
    kelvin_header = "x-api-\u212aey: superOpaqueSecret123456"
    assert rh._SECRET_HEADER_GATE_RE.search(kelvin_header)
    assert "superOpaqueSecret123456" not in rh.redact_header_credentials(kelvin_header)


# ---------------------------------------------------------------------------
# 2. URL / DB connstr / DB query / Webhook pre-gates (agent/redact.py)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "url,secret",
    [
        ("https://mySuperBareToken9876@github.com/org/repo.git", "mySuperBareToken9876"),
        ("http://mySuperBareToken9876@internal.example/path", "mySuperBareToken9876"),
        ("wss://mySuperBareToken9876@stream.example/ws", "mySuperBareToken9876"),
        ("ws://mySuperBareToken9876@stream.example/ws", "mySuperBareToken9876"),
        ("git://mySuperBareToken9876@git.example/repo", "mySuperBareToken9876"),
        ("ssh://mySuperBareToken9876@host.example/repo", "mySuperBareToken9876"),
        ("ftp://mySuperBareToken9876@files.example/pub", "mySuperBareToken9876"),
        ("ftps://mySuperBareToken9876@files.example/pub", "mySuperBareToken9876"),
        ("sftp://mySuperBareToken9876@files.example/pub", "mySuperBareToken9876"),
    ],
)
def test_url_bare_token_pregate_positive(url, secret):
    out = redact.redact_sensitive_text(url, force=True)
    assert secret not in out, out


def test_url_bare_token_and_userinfo_negative():
    samples = [
        "https://example.com/docs/guide?page=2&sort=asc",
        "https://example.com/search?q=user@example.com",
        "https://user:password@example.com/docs",
    ]
    for sample in samples:
        assert redact.redact_sensitive_text(sample, force=True) == sample


def test_url_userinfo_password_still_masked():
    url = "https://alice:RealPass9876@api.example.com/v1"
    out = redact.redact_sensitive_text(url, force=True)
    assert "RealPass9876" not in out
    assert "alice:***@" in out


@pytest.mark.parametrize(
    "scheme",
    ["postgres", "postgresql", "POSTGRESQL", "mysql", "mongodb", "mongodb+srv", "redis", "rediss", "amqp", "amqps"],
)
def test_db_connstr_pregate_all_schemes(scheme):
    pw = "DbSecretPass9876"
    url = f"{scheme}://appuser:{pw}@db.example.com:5432/app"
    out = redact.redact_sensitive_text(url, force=True)
    assert pw not in out, out
    assert "***@" in out


def test_db_connstr_code_file_template_preserved():
    tpl = 'dsn = f"postgresql://{user}:{password}@{host}/db"'
    assert redact.redact_sensitive_text(tpl, force=True, code_file=True) == tpl


@pytest.mark.parametrize(
    "url",
    [
        "mariadb://db.example/app?user=app&password=QueryPwValue99",
        "postgresql+psycopg2://db.example/app?pwd=QueryPwValue99",
        "mysql+pymysql://db.example/app?passwd=QueryPwValue99",
        "redis://cache.example/0?sslpassword=QueryPwValue99",
        "amqp://mq.example/?password=QueryPwValue99",
    ],
)
def test_db_url_query_pregate_all_variants(url):
    out = redact.redact_sensitive_text(url, force=True)
    assert "QueryPwValue99" not in out, out
    assert "***" in out


@pytest.mark.parametrize(
    "url,secret",
    [
        ("https://hooks.slack.com/workflows/T123/A456/987654/SlackSecretToken9", "SlackSecretToken9"),
        ("https://hooks.slack.com/services/T123/B456/SlackSvcSecret99", "SlackSvcSecret99"),
        ("https://hooks.slack-gov.com/triggers/T123/A456/GovTriggerSecret9", "GovTriggerSecret9"),
        ("https://discord.com/api/webhooks/123456789/DiscordHookSecr99", "DiscordHookSecr99"),
        ("https://canary.discord.com/api/v10/webhooks/123456789/CanaryHookSecr99", "CanaryHookSecr99"),
        ("https://discordapp.com/api/webhooks/123456789/LegacyHookSecr99", "LegacyHookSecr99"),
        ("https://org.webhook.office.com/webhookb2/OfficeWebhookSecret99", "OfficeWebhookSecret99"),
        ("https://outlook.office.com/webhook/OutlookHookSecret99", "OutlookHookSecret99"),
        (
            "https://prod-01.westus.logic.azure.com/workflows/abc/triggers/manual/paths/invoke?api-version=1&sig=AzureSigSecret99",
            "AzureSigSecret99",
        ),
        (
            "https://env.api.powerplatform.com/powerautomate/automations/direct/workflows/abc?sig=PowerPlatSecret99",
            "PowerPlatSecret99",
        ),
    ],
)
def test_webhook_url_pregate_all_branches(url, secret):
    out = redact.redact_sensitive_text(url, force=True)
    assert secret not in out, out
    assert redact.redact_sensitive_text(f"café {url}", force=True) != f"café {url}"


def test_webhook_url_pregate_negative():
    url = "https://example.com/webhooks/12345/publicCallbackToken99"
    assert redact.redact_sensitive_text(url, force=True) == url


# ---------------------------------------------------------------------------
# 3. Telegram & Discord tokens
# ---------------------------------------------------------------------------


def test_telegram_pregate_positive_and_negative():
    body = "AAHdqTcvCH1vGWJxfSeofSAs0K5PALDsaw"
    for sample in (
        f"12345678:{body}",
        f"https://api.telegram.org/bot1234567890:{body}/getMe",
        f'msg="line\\n98765432:{body}"',
        f"\x1b[32m12345678:{body}\x1b[0m",
    ):
        out = redact.redact_sensitive_text(sample, force=True)
        assert body not in out, out
        assert ":***" in out
    # Fewer than 8 digits before ':' must not match.
    short = f"1234567:{body}"
    assert redact.redact_sensitive_text(short, force=True) == short
    # Long digit run without ':' must stay linear (no quadratic backtracking in gate).
    zeros = "_typelessdata: " + "0" * 100_000 + "\n"
    t0 = time.perf_counter()
    assert redact.redact_sensitive_text(zeros, force=True) == zeros
    assert (time.perf_counter() - t0) < 0.5


def test_discord_token_still_masked():
    tok = _make_discord_token()
    out = redact.redact_sensitive_text(f"bot={tok}", force=True)
    assert tok not in out


# ---------------------------------------------------------------------------
# 4. CLI secret flags, login -p, argv lists
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "flag",
    [
        "--password", "-password", "--passwd", "--passphrase", "--pass",
        "--token", "-token", "--tokens",
        "--api-key", "--api_key", "--apikey",
        "--client-secret", "--client_secret",
        "--access-key", "--access_key",
        "--account-key", "--account_key",
        "--auth-token", "--auth_token",
        "--session-token", "--session_token",
        "--secret", "--secrets", "--bearer", "--credential", "--credentials",
    ],
)
def test_cli_secret_flag_keyword_gate_covers_every_flag(flag):
    secret = "cliFlagSecretValue99"
    for sep in (" ", "="):
        cmd = f"tool {flag}{sep}{secret}"
        out = redact.redact_sensitive_text(cmd, force=True)
        assert secret not in out, f"leaked in {cmd!r} -> {out!r}"


def test_cli_non_secret_flags_unchanged():
    cmd = "tool --verbose --output-dir /tmp/out --max-workers 4 --format=json --dry-run"
    assert redact.redact_sensitive_text(cmd, force=True) == cmd


@pytest.mark.parametrize("tool", ["docker", "podman", "nerdctl"])
def test_cli_login_gate_positive_and_case(tool):
    secret = "registryPass9988"
    out = redact.redact_sensitive_text(f"{tool} login -u me -p {secret}", force=True)
    assert secret not in out
    # _CLI_LOGIN_P_RE is case-sensitive on 'login'; uppercase remains untouched.
    upper = f"{tool.upper()} LOGIN -u me -p {secret}"
    assert redact.redact_sensitive_text(upper, force=True) == upper


def test_cli_argv_list_gate_positive_and_negative():
    secret = "argvSecretValue99"
    for cmd in (
        f"['tool', '--token', '{secret}']",
        f'["docker", "login", "-p", "{secret}"]',
        f'["DOCKER", "LOGIN", "-p", "{secret}"]',
    ):
        out = redact.redact_sensitive_text(cmd, force=True)
        assert secret not in out, f"leaked in {cmd!r} -> {out!r}"
    safe = "['tool', '--verbose', 'true', '--format', 'json']"
    assert redact.redact_sensitive_text(safe, force=True) == safe


# ---------------------------------------------------------------------------
# 5. Known prefix substring trie gate
# ---------------------------------------------------------------------------


def test_prefix_gate_matches_every_registered_substring_and_updates_for_plugins():
    for sub in redact._PREFIX_SUBSTRINGS:
        assert redact._has_known_prefix_substring(f"before {sub} after"), f"missed {sub!r}"
    assert not redact._has_known_prefix_substring("plain clean prose with no vendor prefixes")

    custom = r"zzperf-[A-Za-z0-9]{16,}"
    try:
        assert not redact._has_known_prefix_substring("zzperf-1234567890abcdef")
        assert redact.register_redaction_patterns([custom], source="perf-test") == 1
        assert redact._has_known_prefix_substring("zzperf-1234567890abcdef")
        out = redact.redact_sensitive_text("k=zzperf-1234567890abcdef", force=True)
        assert "1234567890abcdef" not in out
    finally:
        redact._reset_plugin_redaction_patterns()
    assert not redact._has_known_prefix_substring("zzperf-1234567890abcdef")


# ---------------------------------------------------------------------------
# 6. file_safety cache invalidation & symlink safety
# ---------------------------------------------------------------------------


def test_file_safety_cache_invalidates_on_home_change_profile_and_symlinks(tmp_path, monkeypatch):
    root1 = tmp_path / "hermes1"
    root2 = tmp_path / "hermes2"
    for r in (root1, root2):
        (r / "vault").mkdir(parents=True)
        (r / "vault" / "vault.key").write_text("k", encoding="utf-8")
        (r / "auth.json").write_text("a", encoding="utf-8")
    outside = tmp_path / "outside.txt"
    outside.write_text("ok", encoding="utf-8")

    monkeypatch.setattr(fs, "_hermes_home_path", lambda: root1)
    monkeypatch.setattr(fs, "_hermes_root_path", lambda: root1)
    assert fs.get_read_block_error(str(outside)) is None
    assert fs.get_read_block_error(str(root1 / "auth.json")) is not None
    assert fs.get_read_block_error(str(root2 / "auth.json")) is None

    # Mutating the returned list must not corrupt the cached snapshot.
    dirs = fs._credential_store_dirs()
    dirs.clear()
    assert fs.get_read_block_error(str(root1 / "auth.json")) is not None

    # Monkeypatching home/root invalidates immediately.
    monkeypatch.setattr(fs, "_hermes_home_path", lambda: root2)
    monkeypatch.setattr(fs, "_hermes_root_path", lambda: root2)
    assert fs.get_read_block_error(str(root2 / "auth.json")) is not None
    assert fs.get_read_block_error(str(root1 / "auth.json")) is None

    # Creating a new profile dir invalidates immediately (st_nlink + mtime_ns).
    new_prof = root2 / "profiles" / "fresh"
    new_prof.mkdir(parents=True)
    new_auth = new_prof / "auth.json"
    new_auth.write_text("secret", encoding="utf-8")
    assert fs.get_read_block_error(str(new_auth)) is not None

    # Newly created symlink pointing into vault MUST still be blocked (no per-target caching).
    link = tmp_path / "innocent_link.txt"
    assert fs.get_read_block_error(str(link)) is None
    link.symlink_to(root2 / "vault" / "vault.key")
    err = fs.get_read_block_error(str(link))
    assert err is not None and "vault" in err

    # Replacing a symlinked home target invalidates immediately.
    real_a = tmp_path / "real_a"
    real_b = tmp_path / "real_b"
    real_a.mkdir()
    real_b.mkdir()
    (real_a / "auth.json").write_text("a", encoding="utf-8")
    (real_b / "auth.json").write_text("b", encoding="utf-8")
    home_link = tmp_path / "home_link"
    home_link.symlink_to(real_a)
    monkeypatch.setattr(fs, "_hermes_home_path", lambda: home_link)
    monkeypatch.setattr(fs, "_hermes_root_path", lambda: home_link)
    assert fs.get_read_block_error(str(real_a / "auth.json")) is not None
    assert fs.get_read_block_error(str(real_b / "auth.json")) is None
    home_link.unlink()
    home_link.symlink_to(real_b)
    assert fs.get_read_block_error(str(real_b / "auth.json")) is not None
    assert fs.get_read_block_error(str(real_a / "auth.json")) is None


# ---------------------------------------------------------------------------
# 7. Measurable performance assertions
# ---------------------------------------------------------------------------


def test_file_safety_50_warm_calls_resolve_only_targets(tmp_path, monkeypatch):
    root = tmp_path / "hermes"
    (root / "profiles" / "a").mkdir(parents=True)
    (root / "profiles" / "b").mkdir(parents=True)
    target = str(tmp_path / "project" / "app.py")
    monkeypatch.setattr(fs, "_hermes_home_path", lambda: root)
    monkeypatch.setattr(fs, "_hermes_root_path", lambda: root)

    # Warm snapshot once.
    assert fs.get_read_block_error(target) is None

    orig_resolve = Path.resolve
    count = 0

    def counting_resolve(self, *args, **kwargs):
        nonlocal count
        count += 1
        return orig_resolve(self, *args, **kwargs)

    with patch.object(Path, "resolve", counting_resolve):
        for _ in range(50):
            assert fs.get_read_block_error(target) is None

    assert count <= 60, f"expected <= 60 Path.resolve calls for 50 warm checks, got {count}"


def test_100kb_clean_prose_and_code_redaction_is_fast():
    base_prose = (
        "The quick brown fox jumps over the lazy dog while reading documentation at line 42. "
        "Configuration options control logging, retries, timeouts, and cache sizing for workers. "
        "See section 3.1 for details on --verbose, --output-dir, --max-workers, and --format=json. "
        "Function compute_metrics(items, threshold=0.5) returns summary statistics for a batch.\n"
        "def process_record(record: dict) -> dict:\n"
        '    return {"id": record["id"], "status": "ok", "count": len(record.get("tags", []))}\n'
        "Note: url https://example.com/docs/guide?page=2&sort=asc returns paginated HTML content.\n"
    )
    prose_100k = (base_prose * ((100_000 // len(base_prose)) + 1))[:100_000]

    # Warm regex caches.
    redact.redact_sensitive_text(prose_100k, force=True)
    t0 = time.perf_counter()
    for _ in range(5):
        out = redact.redact_sensitive_text(prose_100k, force=True)
    prose_ms = (time.perf_counter() - t0) * 1000 / 5
    assert out == prose_100k

    t0 = time.perf_counter()
    for _ in range(5):
        rh.redact_header_credentials(prose_100k)
    hdr_ms = (time.perf_counter() - t0) * 1000 / 5

    t0 = time.perf_counter()
    for _ in range(5):
        redact._redact_url_credentials(prose_100k, False)
    url_ms = (time.perf_counter() - t0) * 1000 / 5

    assert prose_ms < 90.0, f"100KB prose redaction too slow: {prose_ms:.1f} ms"
    assert hdr_ms < 5.0, f"100KB header redaction too slow: {hdr_ms:.2f} ms"
    assert url_ms < 5.0, f"100KB url redaction too slow: {url_ms:.2f} ms"
