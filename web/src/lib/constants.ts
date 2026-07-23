// Mirrored verbatim from the backend. The strings must match exactly: `mode` selects a
// code path in app/gpu/generate.py, and `failure_vector` is validated server-side in
// app/data/failures.py (an unknown value is rejected). The one-line labels are the UI's
// job — every choice on screen explains itself.

export const EDIT_MODE = "Edit the reference photo"
export const SCRATCH_MODE = "Generate from scratch"
export type GenerateMode = typeof EDIT_MODE | typeof SCRATCH_MODE

export const DEFAULT_MODE: GenerateMode = EDIT_MODE

export const MODES: { value: GenerateMode; label: string; help: string }[] = [
  {
    value: EDIT_MODE,
    label: "Edit the reference photo",
    help: "img2img from the real photo. Keeps the product's pose and framing; the scene follows the prompt only as far as denoise strength allows.",
  },
  {
    value: SCRATCH_MODE,
    label: "Generate from scratch",
    help: "txt2img from pure noise. No photo to anchor it, so the prompt genuinely places the product — and the fine-tune is unmistakable, because the base model has nothing to copy.",
  },
]

// Sorted alphabetically to match the backend's `sorted(FAILURE_VECTORS)` ordering.
export const DEFAULT_FAILURE_VECTOR = "GEOMETRY_DISTORTION"

export const FAILURE_VECTORS: { value: string; label: string }[] = [
  { value: "GEOMETRY_DISTORTION", label: "Geometry distortion — the object's shape is wrong" },
  { value: "IDENTITY_LOSS", label: "Identity loss — it isn't recognisably the product" },
  { value: "LIGHTING_MISMATCH", label: "Lighting mismatch — the light doesn't fit the scene" },
  { value: "PROMPT_DRIFT", label: "Prompt drift — it ignored what the prompt asked for" },
  { value: "TEXTURE_ARTIFACT", label: "Texture artifact — the surface looks artificial" },
]

// Every metric states what it measures AND what it is blind to. A score shown without its
// blind spot invites more trust than it has earned, which is the failure this product
// exists to argue against. Mirrors app/evaluation/metrics.py.
export const METRICS: {
  key: "clip" | "dino" | "lpips"
  label: string
  measures: string
  misses: string
  gated: boolean
}[] = [
  {
    key: "clip",
    label: "CLIP",
    measures: "Does the image match the prompt?",
    misses: "Blind to identity — a beautiful photo of the wrong duck scores well here.",
    gated: true,
  },
  {
    key: "dino",
    label: "DINO",
    measures: "Is it still the same product?",
    misses: "Blind to the prompt — the right duck in completely the wrong scene scores well here.",
    gated: true,
  },
  {
    key: "lpips",
    label: "LPIPS",
    measures: "How far is it from the source photo? (lower is closer)",
    misses:
      "Measures distance to a source image, which does not exist when generating from scratch — so it is reported, never gated.",
    gated: false,
  },
]
