"""`LanguageToolChecker` through the real language-tool-python client code with a faked HTTP
layer and a faked server process (no Java, no JVM, no network): the release check, one server per
language with its language set once, the request parameters, match parsing (4-byte characters
included), Java version in `info`, and errors as OSError."""

import copy
import hashlib
import json
import zipfile

import language_tool_python
import language_tool_python.server as lt_server
import pytest

from dllm_planners.metrics import languagetool as lt


class FakeProc:
    stdin = None
    pid = 0

    def poll(self):
        return None


class FakeResponse:
    def __init__(self, payload, status=200):
        self.payload = payload
        self.status_code = status
        self.content = b"not json"

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def json(self):
        if self.payload is None:
            raise json.decoder.JSONDecodeError("bad", "x", 0)
        return copy.deepcopy(self.payload)  # the client mutates what it gets


def lt_match(offset, length, rule_id, category, issue="grammar", context="", ctx_offset=0):
    return {
        "message": "msg",
        "shortMessage": "",
        "replacements": [{"value": "fix"}],
        "offset": offset,
        "length": length,
        "context": {"text": context, "offset": ctx_offset, "length": length},
        "sentence": context,
        "type": {"typeName": "Other"},
        "rule": {
            "id": rule_id,
            "description": "d",
            "issueType": issue,
            "category": {"id": category, "name": category.title()},
        },
    }


@pytest.fixture
def release(tmp_path, monkeypatch):
    """A stamped release folder made by `fetch` from a tiny zip."""
    payload = tmp_path / "lt.zip"
    with zipfile.ZipFile(payload, "w") as zf:
        zf.writestr(f"LanguageTool-{lt.LT_VERSION}/languagetool-server.jar", b"jar")
        zf.writestr(f"LanguageTool-{lt.LT_VERSION}/libs/a.jar", b"lib")
    data = payload.read_bytes()
    monkeypatch.setattr(lt, "LT_SHA256", hashlib.sha256(data).hexdigest())
    dest = tmp_path / "cache"
    lt.fetch(dest, opener=lambda url: [data], log=lambda m: None)
    return dest


@pytest.fixture
def http(monkeypatch, release):
    calls = []
    replies = {"check": {"matches": []}}

    def fake_get(url, params=None, **kw):
        calls.append(("get", url, dict(params or {})))
        assert url.endswith("/v2/languages")
        return FakeResponse(
            [
                {"name": "Spanish", "code": "es", "longCode": "es"},
                {"name": "English (US)", "code": "en", "longCode": "en-US"},
            ]
        )

    def fake_post(url, data=None, **kw):
        calls.append(("post", url, dict(data or {})))
        assert url.endswith("/v2/check")
        return FakeResponse(replies["check"])

    def fake_start(self):
        self._server = FakeProc()

    monkeypatch.setattr(lt_server.requests, "get", fake_get)
    monkeypatch.setattr(lt_server.requests, "post", fake_post)
    monkeypatch.setattr(language_tool_python.LanguageTool, "_start_local_server", fake_start)
    monkeypatch.setattr(language_tool_python.LanguageTool, "_terminate_server", lambda self: None)
    monkeypatch.setattr(lt, "java_status", lambda: (True, "Java 17"))
    monkeypatch.setattr(lt, "java_version", lambda: (17, 'openjdk version "17.0.12" 2024-07-16'))
    monkeypatch.delenv("LTP_JAR_DIR_PATH", raising=False)
    monkeypatch.setenv("LTP_PATH", str(release))
    return calls, replies


def test_matches_are_parsed_and_each_language_is_set_once(http, release):
    calls, replies = http
    text = "Los niños juega en el parque."
    replies["check"] = {
        "matches": [lt_match(10, 5, "ES_AGREEMENT", "AGREEMENT_VERBS", context=text, ctx_offset=10)]
    }
    checker = lt.LanguageToolChecker(release)
    first = checker.check(text, "es")
    assert first == [
        {
            "rule_id": "ES_AGREEMENT",
            "category": "AGREEMENT_VERBS",
            "issue_type": "grammar",
            "offset": 10,
            "length": 5,
            "text": "juega",
        }
    ]
    checker.check(text, "es")
    checker.check("He go home.", "en")
    checker.check("He go home.", "en")
    posts = [c for c in calls if c[0] == "post"]
    assert [p[2]["language"] for p in posts] == ["es", "es", "en-US", "en-US"]
    assert all("motherTongue" not in p[2] and "level" not in p[2] for p in posts)
    assert sum(1 for c in calls if c[0] == "get") == 2  # one /v2/languages per language
    info = checker.info("en")
    assert info["lt_language"] == "en-US"
    assert info["java_version"] == 'openjdk version "17.0.12" 2024-07-16'
    checker.close()


def test_offsets_after_a_4_byte_character_are_python_offsets(http, release):
    _, replies = http
    text = "😀 He go home."
    # LanguageTool counts UTF-16 units: the emoji is 2, so "go" is at 6 for Java, 5 for Python
    replies["check"] = {
        "matches": [lt_match(6, 2, "HE_VERB_AGR", "GRAMMAR", context=text, ctx_offset=6)]
    }
    (m,) = lt.LanguageToolChecker(release).check(text, "en")
    assert m["offset"] == 5 and m["text"] == "go"  # sliced from our text, not the context


def test_a_bad_server_answer_is_an_oserror(http, release):
    _, replies = http
    replies["check"] = None  # not JSON: the client raises LanguageToolError
    with pytest.raises(OSError, match="check failed"):
        lt.LanguageToolChecker(release).check("text", "en")


def test_a_changed_release_is_refused_before_any_server_starts(http, release):
    calls, _ = http
    (lt.release_dir(release) / "libs" / "a.jar").write_bytes(b"patched")
    with pytest.raises(OSError, match="differs from its stamp"):
        lt.LanguageToolChecker(release).check("text", "en")
    assert calls == []
