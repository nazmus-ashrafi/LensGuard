"""The single source of truth for environment configuration.

Nothing else in the app reads os.environ or calls load_dotenv. Import `settings`
from here. Fail fast at startup if required config is missing (pydantic does this
for us — a missing required field raises on construction).

Only the fields needed so far are declared; more get added as boxes land.
"""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",  # tolerate env vars we haven't declared yet
    )

    # The Google Cloud block (project id, bucket, dataset, credentials) was removed on
    # 2026-07-23. It was four REQUIRED fields, so `import lensguard` raised unless a
    # private .env sat in the working directory — which made the package uninstallable
    # for anyone but us. Nothing that survived the OSS restructure read them; the ledger
    # is local SQLite. Cloud storage returns, if it returns, as an optional extra whose
    # settings are loaded only when that extra is installed.

    # --- Retention (matches the GCS lifecycle rule + BigQuery table expiry) ---
    retention_days: int = 30

    # --- Model & training (Box 3). These are the knobs the training core reads;
    # no hyperparameter is ever a literal in the loop. bf16 is used on cuda only. ---
    base_model: str = "sd-legacy/stable-diffusion-v1-5"  # tiny-sd is the CPU fallback
    # "auto" resolves at use: cuda, then mps, then cpu. It is not "cuda" any more —
    # that was correct for a ZeroGPU Space and wrong for every machine `pip install
    # lensguard` runs on, where it made scoring raise "Torch not compiled with CUDA
    # enabled". An explicit value is still honoured.
    device: str = "auto"
    lora_rank: int = 4
    learning_rate: float = 1e-4
    resolution: int = 512
    micro_train_steps: int = 300        # the quota-sized live run; baseline uses more

    # --- Inference (Box 4a). Every value here was changed on measured evidence
    # (2026-07-17); the originals quietly suppressed the product's whole point.
    #
    # strength 0.5 -> 0.75. At 0.5 the reference photo anchors the scene so hard that the
    #   prompt is inert (asked for lava; got the original gravel at every strength up to
    #   0.95) AND the comparison is illegible — the reference hands the model the duck, so
    #   base and adapter both return a duck. That is the same img2img@0.5 trap that made
    #   our first fine-tune look like a failure. Near 0.8 the base collapses to a blob
    #   while the adapter holds the product: the fine-tune's value, finally visible.
    #
    # LCM dropped from the generate path. LCM is distilled for guidance ~1-2, and guidance
    #   is precisely the knob that makes a prompt steer. Box 1 chose it on speed and
    #   eyeballed quality — nobody measured *prompt adherence*, which is the product's
    #   core claim. It bought ~1s against a ~120s/day quota a visitor barely touches: the
    #   wrong trade. `infer.img2img(lcm=True)` still works; generate just doesn't use it.
    denoise_strength: float = 0.75
    generate_steps: int = 30
    guidance_scale: float = 7.5

    # The @spaces.GPU reservation is DYNAMIC (gpu/generate.py::get_generate_duration), sized from
    # the real work so a visitor's daily quota isn't spent on an over-reservation and the call gets
    # better queue priority. One generate renders TWO images (asset + base comparison), so the
    # estimate is base + 2 * generate_steps * sec_per_step, clamped to the ceiling below.
    #
    # ⚠️ ZeroGPU MULTIPLIES what we ask for. spaces/zero/client.py: a non-'xlarge' GPU scales the
    # request by `duration_factor`, which is 1.5 here. That is the whole explanation for the old
    # "90s requested" mystery: the code asked for 60, ZeroGPU scheduled 90. So the number a visitor
    # is actually charged is ~1.5x these values — 15s below becomes ~23s scheduled.
    #
    # Values below are MEASURED, not guessed (2026-07-18, live Space, worst case — the run included
    # a cold adapter fetch):
    #     render 3.3s for 2x30 steps => ~0.055 s/step   |   GCS + BigQuery I/O 1.1s   |   total 4.3s
    # We keep a ~3.5x margin over that, because undershooting is the one dangerous direction:
    # ZeroGPU kills a call that outlives its reservation.
    gpu_generate_base_sec: int = 6         # measured I/O 1.1s + adapter fetch + allocation variance
    # CLIP + DINO over one image, with both models already warm (see metrics.warm()). Two
    # small forward passes; the generous figure covers a cold cache line, not the models.
    gpu_score_sec: float = 1.5
    gpu_generate_sec_per_step: float = 0.15  # measured 0.055, ~2.7x margin
    gpu_generate_duration_sec: int = 30    # hard ceiling the dynamic estimate is clamped to

    # --- Evaluation (Box 5). Which models do the measuring; established implementations
    # from the hub, never hand-rolled. ---
    clip_model: str = "openai/clip-vit-base-patch32"   # image<->text agreement
    siglip_model: str = "google/siglip-base-patch16-224"  # image<->text, sigmoid-trained
    dino_model: str = "facebook/dino-vits16"           # subject identity vs the reference
    lpips_net: str = "alex"                            # perceptual distance backbone

    # --- Derived thresholds. NOT chosen — fitted to 97 blind human labels by maximising
    # Youden's J on a calibration split frozen before any labelling.
    # Provenance: gs://<bucket>/calibration/v1/thresholds.json (n=69 calibration,
    # 11 accept / 58 reject). Do not edit these by hand; re-run scripts/derive_thresholds.py.
    clip_threshold: float = 0.1813
    dino_threshold: float = 0.7158

    # 🔴 The gate is DERIVED but NOT ENFORCED, and that is the finding, not an oversight.
    #
    # Held-out Youden's J came out at **-0.052** (sensitivity 60% + specificity 34.8% - 1)
    # against a majority-class baseline of 82.1% agreement. A J at or below zero means the
    # rule does not discriminate on unseen data. So the scores are computed and shown next
    # to these thresholds, and no PASS/FAIL verdict is claimed and nothing is blocked.
    #
    # The thresholds were NOT re-tuned to rescue that number: re-fitting after seeing the
    # held-out split is the exact self-deception the split exists to prevent. Enforcing a
    # gate that failed its own validation would be statistical theatre — a verdict wearing
    # authority it has not earned — and this product is a claim about measurement.
    #
    # Flipping this to True requires a NEW derivation (v2) that validates, not an edit here.
    gate_enforced: bool = False

    # Owner-only. The blind-labelling endpoints WRITE to the corpus the thresholds are
    # derived from, so they are registered only where the owner runs the app — never on the
    # public Space, where anyone could inject labels into the evidence a future v2 would be
    # fitted to. Read-only provenance (`calibration_report`, `calibration_corpus`) is
    # unaffected and always public: that is the point of the calibration tab.
    #
    # A deliberate kill switch, which AGENTS.md permits, and not a speculative flag: it is
    # the deployment boundary for the one surface that can corrupt the evidence.
    calibration_labelling_enabled: bool = False

    # --- Weights & Biases (Box 3). Optional: if the key is unset, tracking is a
    # no-op. Tracking failures are logged and swallowed — never fatal to a run. ---
    wandb_api_key: str | None = None
    wandb_project: str = "lensguard"


settings = Settings()  # constructed once, imported everywhere
