"""The candidate contract.

Two things here are load-bearing rather than incidental.

**The registry must import with no model framework installed.** Both `prepare` and
the leaderboard use it on machines without torch. `Gate.load()` reads only the frozen
file. The import-boundary tripwire cannot catch heavy imports in the registry on its
own, because the rest of `candidates/` is exempt by design.

**Direction is the thing that was silently wrong.** Until 2026-07-24 everything was
compared with `>=`, so a perfectly separable LPIPS column reported J = 0.0 — "no better
than chance" for a metric that separates the classes exactly.
"""

from __future__ import annotations

import ast
import logging
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from lensguard.candidates import registry


class TestTheRegistryIsUsableWithoutTheModels:
    def test_importing_it_does_not_import_torch(self):
        """Run in a fresh interpreter — an earlier test may already have imported torch."""
        code = (
            "import sys; from lensguard.candidates import registry; "
            "assert registry.get('clip').extra == 'metrics'; "
            "print('torch' in sys.modules or 'transformers' in sys.modules)"
        )
        out = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, encoding="utf-8", check=True
        )
        assert out.stdout.strip() == "False", (
            "the registry pulled in a heavy dependency at import; every question asked of "
            "it on a bare install would become an ImportError"
        )

    def test_a_candidate_states_its_extra_and_modules_without_loading_them(self):
        clip = registry.get("clip")
        assert clip.extra == "metrics"
        assert clip.requires == ("torch", "transformers")

    def test_scoring_with_ollama_does_not_import_the_metrics_stack(self):
        code = (
            "import sys; "
            "from lensguard.candidates import judges, registry; "
            "judges.score = lambda *args, **kwargs: 0.75; "
            "assert registry.get('ollama:llava').score('image', prompt='p') == 0.75; "
            "print('torch' in sys.modules or 'transformers' in sys.modules or "
            "'PIL' in sys.modules)"
        )
        out = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, encoding="utf-8", check=True
        )
        assert out.stdout.strip() == "False", (
            "the base-install judge reached the optional metrics stack despite declaring "
            "that it needs no extra"
        )


class TestDirection:
    def test_lpips_is_a_distance(self):
        assert registry.get("lpips").higher_is_better is False, (
            "hardcoding >= for everything made a perfectly separable LPIPS column report "
            "J = 0.0; this is the declaration that prevents it"
        )

    def test_the_image_metrics_are_similarities(self):
        assert registry.get("clip").higher_is_better is True
        assert registry.get("dino").higher_is_better is True

    def test_directions_resolve_from_the_registry(self):
        assert registry.directions(["clip", "lpips"]) == {"clip": True, "lpips": False}

    def test_an_unknown_candidate_defaults_to_higher_is_better(self):
        # Imported corpora carry someone else's columns. The default is the historic
        # assumption, which is why the config override below exists.
        assert registry.directions(["clipi"]) == {"clipi": True}

    def test_a_config_override_wins_over_everything(self):
        """The reason `higher_is_better` is in lensguard.yaml.

        `dreambench-concept`'s `clipi_score` is not a candidate we ship, and only its
        author can say which way it points.
        """
        resolved = registry.directions(
            ["clipi", "lpips"], overrides={"clipi": False, "lpips": True}
        )
        assert resolved == {"clipi": False, "lpips": True}


class TestWhatASampleMustCarry:
    def test_clip_needs_a_prompt(self):
        clip = registry.get("clip")
        assert clip.needs_prompt is True
        assert clip.can_score({"prompt": "a duck"}) is True
        assert clip.can_score({"prompt": None}) is False
        assert clip.can_score({"prompt": ""}) is False

    def test_dino_needs_a_reference(self):
        dino = registry.get("dino")
        assert dino.needs_reference is True
        assert dino.can_score({"reference": "ref/a.png"}) is True
        assert dino.can_score({}) is False

    def test_a_missing_requirement_is_coverage_not_an_exception(self):
        """A candidate that cannot score a sample says so before anything is loaded.

        Discovering it part-way through a corpus would leave a half-scored run; reporting
        it up front is what lets the leaderboard skip a candidate *with its reason*.
        """
        assert registry.get("clip").can_score({"reference": "r.png"}) is False


class TestJudges:
    def test_a_judge_is_addressed_by_provider_and_model(self):
        judge = registry.get("ollama:llava")
        assert judge is not None
        assert judge.extra == "", "the local judge must work on a bare install"
        assert judge.cost == 0.0
        assert judge.needs == (registry.NEEDS_PROMPT,)
        assert judge.implemented is True

    def test_openai_is_not_a_registered_judge(self):
        assert registry.get("openai:gpt-4o-mini") is None

    def test_an_unknown_provider_is_not_invented(self):
        assert registry.get("acme:model") is None

    def test_a_bare_provider_with_no_model_is_not_a_candidate(self):
        assert registry.get("ollama") is None


class TestUnknownCandidates:
    def test_get_returns_none_rather_than_guessing(self):
        assert registry.get("nonsense") is None

    def test_the_builtin_names_are_what_prepare_offers(self):
        assert registry.names() == ["clip", "dino", "siglip", "lpips"]

    def test_every_candidate_claiming_to_be_implemented_can_actually_score(self):
        """🔴 The rule that kept siglip out of the registry until it could score.

        A candidate `prepare` reports as available, and pre-fetches weights for, must not
        then fail at the first image. That is worse than not offering it: the check passed,
        so the user believes the run is safe.

        Judge dispatch is guarded separately below because its scorer is provider-based,
        rather than one function per full `provider:model` name.
        """
        # Inspect the implementation without importing it. Importing metrics here made
        # this guard itself fail on the base install it is supposed to protect.
        metrics_path = Path(registry.__file__).with_name("metrics.py")
        module = ast.parse(metrics_path.read_text(encoding="utf-8"))
        functions = {
            node.name for node in module.body if isinstance(node, ast.FunctionDef)
        }
        for candidate in registry.BUILTIN:
            assert f"{candidate.name}_score" in functions, (
                f"{candidate.name} claims implemented=True but metrics.py has no scorer "
                "for it — prepare would accept it and the run would die at image one"
            )


class TestSuppliedScores:
    def test_the_file_and_its_digest_identify_the_scores(self):
        candidate = registry.supplied("mymetric", "scores/m.csv", "ab" * 32, higher_is_better=False)
        assert candidate.model_snapshot == "scores/m.csv@" + "ab" * 32
        assert candidate.higher_is_better is False
        assert candidate.needs == () and candidate.can_score({})
        candidate.prefetch()  # no weights to fetch
        # Availability checks and weight fetches look names up here, so they never see it.
        assert registry.get("mymetric") is None


class TestPrefetch:
    def test_a_candidate_with_no_weights_is_a_no_op(self):
        # A judge downloads nothing here: Ollama pulls its own models, and an API has none.
        registry.get("ollama:llava").prefetch()

    def test_the_metrics_name_the_model_they_would_download(self):
        # Named on the descriptor so `prepare` can report the fetch without importing it.
        assert registry.get("clip").model_id == "openai/clip-vit-base-patch32"
        assert registry.get("dino").model_id == "facebook/dino-vits16"

    def test_every_hugging_face_model_pins_an_immutable_revision(self):
        expected = {
            "clip": "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268",
            "siglip": "7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed",
            "dino": "abe3b354cb6a9b6f146096b14a4a9d7eecbcb4bd",
        }
        assert {
            name: registry.get(name).model_revision for name in expected
        } == expected
        for name in expected:
            candidate = registry.get(name)
            assert candidate.model_snapshot == (
                f"{candidate.model_id}@{candidate.model_revision}"
            )

    def test_prefetch_uses_the_pinned_revision_for_model_and_processor(
        self, monkeypatch
    ):
        transformers = pytest.importorskip("transformers")
        calls = []

        def model(model_id, **kwargs):  # noqa: ANN001
            calls.append(("model", model_id, kwargs))

        def processor(model_id, **kwargs):  # noqa: ANN001
            calls.append(("processor", model_id, kwargs))

        monkeypatch.setattr(transformers.AutoModel, "from_pretrained", model)
        monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", processor)

        candidate = registry.get("clip")
        candidate.prefetch()

        pinned = {"revision": candidate.model_revision, "local_files_only": True}
        assert calls == [
            ("model", candidate.model_id, pinned),
            ("processor", candidate.model_id, {**pinned, "backend": "pil"}),
        ]

    def test_lpips_prepares_the_configured_backbone(self, monkeypatch, capsys):
        lpips = pytest.importorskip("lpips")
        from lensguard.candidates import metrics
        from lensguard.cli import main
        from lensguard.config import settings

        constructor = Mock()
        monkeypatch.setattr(settings, "lpips_net", "alex")
        monkeypatch.setattr(metrics, "_lpips", None)
        monkeypatch.setattr(lpips, "LPIPS", constructor)
        assert main._fetch_weights(["lpips"])
        constructor.assert_called_once_with(net="alex", pretrained=False)
        assert "lpips/alex" in capsys.readouterr().out

    def test_only_missing_files_require_a_download(self, monkeypatch):
        transformers = pytest.importorskip("transformers")
        model = Mock(side_effect=[OSError("not cached"), object()])
        processor = Mock()
        monkeypatch.setattr(transformers.AutoModel, "from_pretrained", model)
        monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", processor)
        registry.get("clip").prefetch()
        assert [c.kwargs["local_files_only"] for c in model.call_args_list] == [True, False]
        assert processor.call_args.kwargs["local_files_only"] is True


class TestScoringDispatch:
    def test_ollama_is_dispatched_to_the_judge_scorer(self, monkeypatch, tmp_path):
        from lensguard.candidates import judges  # noqa: PLC0415

        image = tmp_path / "image.png"
        image.write_bytes(b"image")
        received = {}

        def score(name, actual_image, *, prompt, reference, spec):  # noqa: ANN001
            received.update(
                name=name, image=actual_image, prompt=prompt, reference=reference
            )
            return 0.75

        monkeypatch.setattr(judges, "score", score)
        reference = object()
        value = registry.get("ollama:llava").score(
            image, prompt="a blue mug", reference=reference
        )

        assert value == 0.75
        assert received == {
            "name": "ollama:llava",
            "image": image,
            "prompt": "a blue mug",
            "reference": reference,
        }

    def test_a_candidate_without_a_scorer_says_so(self):
        nameless = registry.Candidate(name="future", measures="", misses="")
        with pytest.raises(NotImplementedError, match="future"):
            nameless.score(object())


class TestPrefetchIsQuietButNotSilent:
    def test_it_restores_the_libraries_logging_level(self, monkeypatch, caplog):
        """Verbosity is lowered for the load report, not permanently.

        DINO's checkpoint has no pooler, so transformers prints a MISSING-params table on
        every load — expected (metrics.py reads the CLS token precisely because the pooler
        is random) and alarming to someone mid-`prepare`. Leaving the level lowered
        afterwards would suppress warnings that do matter.
        """
        transformers = pytest.importorskip("transformers")
        hf_logging = transformers.utils.logging

        def load(*args, **kwargs):
            hub = logging.getLogger("huggingface_hub.utils._http")
            hub.warning("Please set a HF_TOKEN for higher rate limits.")
            hub.warning("Network retry")
            assert not hf_logging.is_progress_bar_enabled()

        monkeypatch.setattr(transformers.AutoModel, "from_pretrained", load)
        monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", load)
        before = hf_logging.get_verbosity()
        progress = hf_logging.is_progress_bar_enabled()
        registry.get("clip").prefetch()
        assert "HF_TOKEN" not in caplog.text and "Network retry" in caplog.text
        assert hf_logging.is_progress_bar_enabled() == progress
        assert hf_logging.get_verbosity() == before

    def test_loading_cached_weights_cannot_start_hub_conversion(self, monkeypatch):
        transformers = pytest.importorskip("transformers")
        key = "DISABLE_SAFETENSORS_CONVERSION"
        monkeypatch.setenv(key, "0")

        def load(*args, **kwargs):
            assert os.environ[key] == "1"

        monkeypatch.setattr(transformers.AutoModel, "from_pretrained", load)
        registry.get("dino").prefetch()
        assert os.environ[key] == "0"

    def test_a_failure_restores_it_too(self, monkeypatch):
        transformers = pytest.importorskip("transformers")
        hf_logging = transformers.utils.logging

        def boom(*_args, **_kwargs):
            raise OSError("no network")

        monkeypatch.setattr(transformers.AutoModel, "from_pretrained", boom)
        before = hf_logging.get_verbosity()
        with pytest.raises(OSError, match="no network"):
            registry.get("clip").prefetch()
        assert hf_logging.get_verbosity() == before, (
            "an interrupted fetch must not leave the process unable to warn about anything"
        )
