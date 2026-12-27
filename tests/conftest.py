"""Stand-ins shared by the fast suite, which runs without the model packages."""

import pytest

from lensguard.candidates import registry


@pytest.fixture(autouse=True)
def words_as_tokens(request, monkeypatch):
    """Count words in place of a model's tokens, and let a prompt have ten of them.

    `prepare` counts the tokens of every prompt that CLIP or SigLIP will read. Their tokenizers
    need the metrics extra and the model files, so only integration tests use the real ones.
    """
    if request.node.get_closest_marker("integration"):
        return

    def prompt_tokens(self, prompts):
        assert self.name in ("clip", "siglip"), f"{self.name} has no text model"
        return 10, [len(prompt.split()) for prompt in prompts]

    monkeypatch.setattr(registry.Candidate, "prompt_tokens", prompt_tokens)
