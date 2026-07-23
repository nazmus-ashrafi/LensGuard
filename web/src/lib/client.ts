// The only transport to the backend. Every backend function (data + GPU) is a Gradio
// endpoint; @gradio/client calls them. No REST, no fetch to a custom API, no EventSource —
// the backend is native Gradio, not FastAPI.

import { Client, handle_file } from "@gradio/client"
import { env } from "@/lib/env"
import { TOKEN_KEY } from "@/lib/quota"

// One connection per tab, reused across calls. The Space cold-starts (~45s); the first
// call awaits this promise, and every later call reuses the live client.
let clientPromise: Promise<Client> | null = null

export function getClient(): Promise<Client> {
  if (!clientPromise) {
    // Auth is fixed at connect time: with a token, ZeroGPU charges the token owner's quota;
    // without one, the anonymous per-IP quota. See lib/token.ts.
    const token = localStorage.getItem(TOKEN_KEY)
    const options = token ? { token: token as `hf_${string}` } : undefined
    clientPromise = Client.connect(env.SPACE_ID, options).catch((err) => {
      clientPromise = null // let the next attempt retry a cold/broken connect
      throw err
    })
  }
  return clientPromise
}

// Drop the memoised connection so the next getClient() reconnects — used when the token
// changes, since which quota is charged is decided at connect time.
export function resetClient(): void {
  clientPromise = null
}

export { handle_file }
