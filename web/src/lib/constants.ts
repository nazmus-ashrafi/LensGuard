// Friendly names for the tags we ship as suggestions — never a filter. An unrecognised tag
// is shown as-is, because the vocabulary belongs to the person doing the labelling.
//
// The authoritative list is the project's own, declared in `lensguard.yaml` and served by
// the API; the Label screen reads it from there. This file only supplies display names for
// the read-only screens, which render whatever tags the ledger already holds.
//
// The `METRICS` table that used to live here was removed with P5.2. It hardcoded what
// three specific metrics measure and miss, so it could only ever explain the demo app's
// three; candidates now carry their own `measures`/`misses` in the config, and the Report
// shows a candidate's blind spot beside its score for any project.

export const FAILURE_VECTORS: { value: string; label: string }[] = [
  { value: "GEOMETRY_DISTORTION", label: "Geometry distortion — the object's shape is wrong" },
  { value: "IDENTITY_LOSS", label: "Identity loss — it isn't recognisably the product" },
  { value: "LIGHTING_MISMATCH", label: "Lighting mismatch — the light doesn't fit the scene" },
  { value: "PROMPT_DRIFT", label: "Prompt drift — it ignored what the prompt asked for" },
  { value: "TEXTURE_ARTIFACT", label: "Texture artifact — the surface looks artificial" },
]
