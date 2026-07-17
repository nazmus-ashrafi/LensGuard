"""Credential resolution — including the branch that leaked a real key.

On 2026-07-17 this module printed a live GCP private key into a public Space's logs.
The blob branch had never been executed by anything: every test and script ran the
local *path* branch, so `Path(blob).exists()` was reached for the first time by a
production server, raised ENAMETOOLONG, and Python quoted the "filename" — the key —
into the traceback.

These tests exist so that cannot recur. The load-bearing one is
`test_no_error_ever_contains_the_secret`: it does not check a message's wording, it
checks that **the secret's bytes appear nowhere in anything raised**. If that ever goes
red, a credential is one traceback away from a log.
"""

from __future__ import annotations

import json

import pytest

from app.storage import credentials

# Shaped like a real service-account key, with an unmistakable canary in the secret.
SECRET_CANARY = "SUPERSECRET-PRIVATE-KEY-MATERIAL-DO-NOT-LOG"
FAKE_KEY = {
    "type": "service_account",
    "project_id": "lensguard-test",
    "private_key_id": "abc123",
    "private_key": f"-----BEGIN PRIVATE KEY-----\n{SECRET_CANARY}\n-----END PRIVATE KEY-----\n",
    "client_email": "test@lensguard-test.iam.gserviceaccount.com",
    "token_uri": "https://oauth2.googleapis.com/token",
}


@pytest.fixture
def built(monkeypatch):
    """Capture what gets handed to google-auth, without needing real credentials."""
    calls = {}

    def from_info(cls, info, **kwargs):
        calls["info"] = info
        return "CREDS"

    def from_file(cls, path, **kwargs):
        calls["file"] = path
        return "CREDS"

    monkeypatch.setattr(
        credentials.service_account.Credentials, "from_service_account_info",
        classmethod(from_info),
    )
    monkeypatch.setattr(
        credentials.service_account.Credentials, "from_service_account_file",
        classmethod(from_file),
    )
    return calls


def _set(monkeypatch, value: str):
    monkeypatch.setattr(credentials.settings, "gcp_credentials_json", value)


def test_blob_form_resolves(monkeypatch, built):
    """The Space form: the value IS the key. This branch is what nothing ever ran."""
    _set(monkeypatch, json.dumps(FAKE_KEY))
    assert credentials.google_credentials() == "CREDS"
    assert built["info"]["client_email"] == FAKE_KEY["client_email"]
    assert "file" not in built, "a JSON blob must never be treated as a filename"


def test_blob_with_surrounding_whitespace_resolves(monkeypatch, built):
    """Pasting into a secrets box tends to add a newline. That must not break auth."""
    _set(monkeypatch, "\n  " + json.dumps(FAKE_KEY) + "\n")
    assert credentials.google_credentials() == "CREDS"
    assert built["info"]["type"] == "service_account"


def test_path_form_resolves(monkeypatch, built, tmp_path):
    """The local form: the value is a path to gcp-key.json."""
    key_file = tmp_path / "gcp-key.json"
    key_file.write_text(json.dumps(FAKE_KEY))
    _set(monkeypatch, str(key_file))
    assert credentials.google_credentials() == "CREDS"
    assert built["file"] == str(key_file)
    assert "info" not in built


def test_no_error_ever_contains_the_secret(monkeypatch, built):
    """THE test. A key must not be able to reach a traceback, however malformed.

    This is the exact shape of the incident: a blob arrives where the code half-expects
    a path. Previously that produced OSError('File name too long: {the entire key}').
    """
    truncated = json.dumps(FAKE_KEY)[:-20]        # valid-looking, unparseable
    _set(monkeypatch, truncated)

    with pytest.raises(RuntimeError) as exc:
        credentials.google_credentials()

    rendered = f"{exc.value!r} {exc.value!s} {exc.value.__cause__!r} {exc.value.__context__!r}"
    assert SECRET_CANARY not in rendered, "THE PRIVATE KEY IS IN THE ERROR — this is the leak"
    assert "-----BEGIN PRIVATE KEY-----" not in rendered
    # The chain must be severed: the chained exception is what leaked, not our message.
    assert exc.value.__cause__ is None
    assert "chars" in str(exc.value), "should describe the value's size, not its bytes"


def test_long_garbage_is_never_stat_ed(monkeypatch, built):
    """A too-long value must fail cleanly, not by asking the OS about it."""
    _set(monkeypatch, "x" * 10_000)               # not JSON, far past any path length
    with pytest.raises(RuntimeError) as exc:
        credentials.google_credentials()
    assert "10000 chars" in str(exc.value)
    assert "x" * 100 not in str(exc.value)


def test_missing_path_fails_clearly(monkeypatch, built):
    _set(monkeypatch, "/no/such/gcp-key.json")
    with pytest.raises(RuntimeError, match="neither a JSON blob"):
        credentials.google_credentials()
