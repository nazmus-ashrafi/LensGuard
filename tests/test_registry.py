"""The candidate contract.

Two things here are load-bearing rather than incidental.

**The registry must import with no model framework installed.** `prepare`, `Gate.load()`
and the leaderboard all ask it questions on machines where torch does not exist, and a
module-scope heavy import would turn every one of those into an ImportError three frames
down. The import-boundary tripwire cannot catch this on its own, because the rest of
`candidates/` is exempt by design.

**Direction is the thing that was silently wrong.** Until 2026-07-24 everything was
compared with `>=`, so a perfectly separable LPIPS column reported J = 0.0 — "no better
than chance" for a metric that separates the classes exactly.
"""

from __future__ import annotations

import subprocess
import sys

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
            [sys.executable, "-c", code], capture_output=True, text=True, check=True
        )
        assert out.stdout.strip() == "False", (
            "the registry pulled in a heavy dependency at import; every question asked of "
            "it on a bare install would become an ImportError"
        )

    def test_a_candidate_states_its_extra_and_modules_without_loading_them(self):
        clip = registry.get("clip")
        assert clip.extra == "metrics"
        assert clip.requires == ("torch", "transformers")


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

    def test_a_paid_judge_declares_a_cost(self):
        assert registry.get("openai:gpt-4o-mini").cost > 0

    def test_an_unknown_provider_is_not_invented(self):
        assert registry.get("acme:model") is None

    def test_a_bare_provider_with_no_model_is_not_a_candidate(self):
        assert registry.get("openai") is None


class TestUnknownCandidates:
    def test_get_returns_none_rather_than_guessing(self):
        assert registry.get("nonsense") is None

    def test_the_builtin_names_are_what_prepare_offers(self):
        assert registry.names() == ["clip", "dino", "siglip", "lpips"]

    def test_every_candidate_claiming_to_be_implemented_can_actually_score(self):
        """🔴 The rule that kept siglip out of the registry until P1.5 landed.

        A candidate `prepare` reports as available, and pre-fetches weights for, must not
        then fail at the first image. That is worse than not offering it: the check passed,
        so the user believes the run is safe.

        ⚠️ This iterates **everything `registry.get` can return**, not just `BUILTIN`. The
        earlier version checked `BUILTIN` alone, which is precisely why the judge hole
        survived — judges are synthesised on demand from `_JUDGE_PROVIDERS` and never appear
        in that tuple.
        """
        from lensguard.candidates import metrics  # noqa: PLC0415

        pytest.importorskip("torch")
        gettable = [*registry.BUILTIN]
        gettable += [registry.get(f"{p}:some-model") for p in registry._JUDGE_PROVIDERS]

        for candidate in gettable:
            if not candidate.implemented:
                continue
            assert hasattr(metrics, f"{candidate.name}_score"), (
                f"{candidate.name} claims implemented=True but metrics.py has no scorer "
                "for it — prepare would accept it and the run would die at image one"
            )

    def test_a_candidate_that_cannot_score_declares_itself_unimplemented(self):
        """The other half: if there is no scorer, the descriptor must say so.

        Without this, the guard above passes vacuously by everyone declaring False.
        """
        for provider in registry._JUDGE_PROVIDERS:
            judge = registry.get(f"{provider}:some-model")
            assert judge.implemented is registry.JUDGES_ARE_IMPLEMENTED
            if not judge.implemented:
                with pytest.raises(NotImplementedError):
                    judge.score(object(), prompt="x")


class TestPrefetch:
    def test_a_candidate_with_no_weights_is_a_no_op(self):
        # A judge downloads nothing here: Ollama pulls its own models, and an API has none.
        registry.get("ollama:llava").prefetch()

    def test_the_metrics_name_the_model_they_would_download(self):
        # Named on the descriptor so `prepare` can report the fetch without importing it.
        assert registry.get("clip").model_id == "openai/clip-vit-base-patch32"
        assert registry.get("dino").model_id == "facebook/dino-vits16"


class TestScoringDispatch:
    def test_a_candidate_without_a_scorer_says_so(self):
        nameless = registry.Candidate(name="future", measures="", misses="")
        with pytest.raises(NotImplementedError, match="future"):
            nameless.score(object())


class TestPrefetchIsQuietButNotSilent:
    def test_it_restores_the_libraries_logging_level(self, monkeypatch):
        """Verbosity is lowered for the load report, not permanently.

        DINO's checkpoint has no pooler, so transformers prints a MISSING-params table on
        every load — expected (metrics.py reads the CLS token precisely because the pooler
        is random) and alarming to someone mid-`prepare`. Leaving the level lowered
        afterwards would suppress warnings that do matter.
        """
        transformers = pytest.importorskip("transformers")
        hf_logging = transformers.utils.logging

        before = hf_logging.get_verbosity()
        registry.get("clip").prefetch()
        assert hf_logging.get_verbosity() == before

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
