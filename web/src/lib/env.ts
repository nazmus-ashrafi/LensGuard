// The single place any VITE_ env var is read. Fail fast at boot if required config
// is missing — mirrors the backend's config discipline (no silent fallbacks).

const SPACE_ID = import.meta.env.VITE_SPACE_ID as string | undefined

if (!SPACE_ID) {
  throw new Error(
    "VITE_SPACE_ID is not set. Copy .env.example to .env and set it to the Gradio " +
      "Space that serves the backend, e.g. NazmusAshrafi/lensguard.",
  )
}

export const env = {
  /** owner/space-name that @gradio/client connects to. */
  SPACE_ID,
} as const
