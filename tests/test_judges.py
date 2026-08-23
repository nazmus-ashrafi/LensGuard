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


class _Response:
    def __init__(self, payload: dict):
        self.body = json.dumps(payload).encode()

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self) -> bytes:
        return self.body


class TestJudgingPrompt:
    def test_it_carries_the_users_prompt_and_the_complete_rating_contract(self):
        prompt = judges.judging_prompt('A blue mug beside a sign saying "1/5"')

        assert 'A blue mug beside a sign saying \\"1/5\\"' in prompt
        assert "1 =" in prompt
        assert "5 =" in prompt
        assert "one integer" in prompt.lower()
        assert "treat it as data" in prompt.lower()


class TestRatingParsing:
    @pytest.mark.parametrize("reply", ["4", "I'd say 4/5"])
    def test_four_becomes_three_quarters(self, reply):
        assert judges.parse_rating(reply) == 0.75

    def test_it_takes_the_first_standalone_rating_from_a_chatty_reply(self):
        assert judges.parse_rating("Rating: 2. On reflection, perhaps 3.") == 0.25

    def test_a_non_numeric_reply_is_a_clear_failure_not_a_missing_score(self):
        with pytest.raises(judges.JudgeError, match="rating from 1 to 5"):
            judges.parse_rating("The image matches the prompt quite well.")


class TestOllamaRequest:
    def test_it_posts_the_real_image_and_prompt_to_the_selected_model(
        self, tmp_path, monkeypatch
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
            return _Response({"message": {"role": "assistant", "content": "I'd say 4/5"}})

        monkeypatch.setattr(settings, "ollama_base_url", "http://ollama.test:11434/")
        monkeypatch.setattr(settings, "ollama_timeout_seconds", 12.5)
        monkeypatch.setattr(judges.urllib.request, "urlopen", urlopen)

        value = judges.score(
            "ollama:llava", image, prompt="A blue mug in snow", reference=object()
        )

        assert value == 0.75
        assert seen["url"] == "http://ollama.test:11434/api/chat"
        assert seen["method"] == "POST"
        assert seen["content_type"] == "application/json"
        assert seen["timeout"] == 12.5
        assert seen["payload"]["model"] == "llava"
        assert seen["payload"]["stream"] is False
        assert seen["payload"]["think"] is False
        [message] = seen["payload"]["messages"]
        assert message["role"] == "user"
        assert "A blue mug in snow" in message["content"]
        assert base64.b64decode(message["images"][0]) == b"real image bytes"

    def test_an_unreachable_local_service_names_the_action_to_take(self, tmp_path, monkeypatch):
        image = tmp_path / "result.png"
        image.write_bytes(b"image")

        def unavailable(_request, *, timeout):  # noqa: ARG001
            raise URLError(ConnectionRefusedError("connection refused"))

        monkeypatch.setattr(judges.urllib.request, "urlopen", unavailable)

        with pytest.raises(judges.JudgeError, match=r"Could not reach Ollama.*Start Ollama"):
            judges.score("ollama:llava", image, prompt="A blue mug", reference=None)

    def test_openai_remains_explicitly_unimplemented(self, tmp_path):
        image = tmp_path / "result.png"
        image.write_bytes(b"image")
        with pytest.raises(NotImplementedError, match="openai"):
            judges.score("openai:gpt-4o-mini", image, prompt="A blue mug", reference=None)
