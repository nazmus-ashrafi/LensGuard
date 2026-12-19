"""The local Ollama judge: prompt, wire request, rating, and honest failures.

The HTTP boundary is mocked here. The fast suite must never require a running Ollama
service, a downloaded model, or network access; what it must pin is the exact request we
would make and how an external reply becomes a score.
"""

from __future__ import annotations

import base64
import json
from urllib.error import URLError

import pytest

from lensguard.candidates import judges
from lensguard.config import settings
from lensguard.project import Candidate
from lensguard.cli import bakeoff


class _Response:
    def __init__(self, payload: dict):
        self.body = json.dumps(payload).encode()

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self) -> bytes:
        return self.body


@pytest.fixture
def spec(monkeypatch):
    replies = {
        "tags": {"models": [{"name": "llava:local", "digest": "test-digest"}]},
        "show": {"capabilities": ["vision"]},
        "version": {"version": "local-test"},
    }
    with monkeypatch.context() as patch:
        patch.setattr(judges, "_request", lambda endpoint, *_: replies[endpoint])
        config = Candidate(name="ollama:llava:local", images=["output"],
                           judge_prompt="Rate alignment with {{prompt}}.")
        return judges.describe([config])[config.name]


def test_description_is_quoted_data(spec):
    prompt = judges.judging_prompt(spec, 'A sign saying "1/5"')
    assert json.dumps('A sign saying "1/5"') in prompt
    assert "Rate alignment" in prompt and "one integer" in prompt
    with pytest.raises(judges.JudgeError, match="description"):
        judges.judging_prompt(spec, None)


@pytest.mark.parametrize("reply", ["I'd say 4/5", "2 or 3", "4.", "0", "6", "4.5", "", "12"])
def test_malformed_rating_stops_scoring(reply):
    with pytest.raises(judges.JudgeError, match="rating from 1 to 5"):
        judges.parse_rating(reply)


def test_ordinal_scores_and_threshold_boundaries():
    assert [judges.parse_rating(str(n)) for n in range(1, 6)] == [0, 0.25, 0.5, 0.75, 1]
    assert bakeoff.rating_rule(0) == "Accept all ratings"
    assert bakeoff.rating_rule(0.75) == "Accept 4/5 or higher"
    assert bakeoff.rating_rule(0.750001) == "Accept only 5/5"
    assert bakeoff.rating_rule(1.000001) == "Reject all ratings"


@pytest.mark.parametrize("changes", [
    {"name": "ollama:llava"}, {"judge_prompt": None}, {"judge_prompt": " "},
    {"images": None}, {"images": ["output", "reference"]}, {"judge_prompt": "{{verdict}}"},
    {"higher_is_better": False}, {"name": "dino"},
])
def test_invalid_judge_is_refused_before_network_access(changes, monkeypatch):
    monkeypatch.setattr(judges, "_request", lambda *_: pytest.fail("unexpected Ollama call"))
    settings = dict(name="ollama:llava:local", judge_prompt="Rate quality.", images=["output"])
    with pytest.raises(judges.JudgeError):
        judges.describe([Candidate(**(settings | changes))])


class TestOllamaRequest:
    def test_it_posts_the_real_image_and_prompt_to_the_selected_model(
        self, tmp_path, monkeypatch, spec
    ):
        image = tmp_path / "result.png"
        image.write_bytes(b"real image bytes")
        seen = {}

        def urlopen(request, *, timeout):  # noqa: ANN001 - stdlib request test double
            seen["url"] = request.full_url
            seen["method"] = request.get_method()
            seen["content_type"] = request.get_header("Content-type")
            seen["payload"] = json.loads(request.data)
            seen["timeout"] = timeout
            return _Response({"model": "llava:local", "done": True, "done_reason": "stop",
                              "message": {"role": "assistant", "content": "4"}})

        monkeypatch.setattr(settings, "ollama_base_url", "http://ollama.test:11434/")
        monkeypatch.setattr(settings, "ollama_timeout_seconds", 12.5)
        monkeypatch.setattr(judges.urllib.request, "urlopen", urlopen)

        value = judges.score(
            "ollama:llava:local", image, spec=spec, prompt="A blue mug in snow", reference=object()
        )

        assert value == 0.75
        assert seen["url"] == "http://ollama.test:11434/api/chat"
        assert seen["method"] == "POST"
        assert seen["content_type"] == "application/json"
        assert seen["timeout"] == 12.5
        assert seen["payload"]["model"] == "llava:local"
        assert seen["payload"]["format"]["enum"] == [1, 2, 3, 4, 5]
        assert seen["payload"]["options"]["temperature"] == 0
        assert seen["payload"]["stream"] is False
        assert seen["payload"]["think"] is False
        [message] = seen["payload"]["messages"]
        assert message["role"] == "user"
        assert "A blue mug in snow" in message["content"]
        assert len(message["images"]) == 1
        assert base64.b64decode(message["images"][0]) == b"real image bytes"

    def test_an_unreachable_local_service_names_the_action_to_take(self, tmp_path, monkeypatch, spec):
        image = tmp_path / "result.png"
        image.write_bytes(b"image")

        def unavailable(_request, *, timeout):  # noqa: ARG001
            raise URLError(ConnectionRefusedError("connection refused"))

        monkeypatch.setattr(judges.urllib.request, "urlopen", unavailable)

        with pytest.raises(judges.JudgeError, match=r"Could not reach Ollama.*Start Ollama"):
            judges.score("ollama:llava:local", image, spec=spec, prompt="A blue mug", reference=None)

    def test_an_unknown_judge_cannot_run(self, tmp_path):
        image = tmp_path / "result.png"
        image.write_bytes(b"image")
        with pytest.raises(NotImplementedError, match="unknown"):
            judges.score("unknown:model", image, prompt="A blue mug", reference=None)
