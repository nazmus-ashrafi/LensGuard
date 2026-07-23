// The optional Hugging Face token. Anonymous ZeroGPU quota is 2 min/day; connecting with a
// user's own token bills the call to THEIR account (5 min/day free, more on PRO). It's stored
// in localStorage and passed to Client.connect (client.ts). quota.ts reads the same key to
// flip the meter's tier. Changing the token resets the client so the next call reconnects
// with the new auth, and fires the quota event so the meter re-reads.

import { resetClient } from "@/lib/client"
import { QUOTA_EVENT, TOKEN_KEY } from "@/lib/quota"

export function getToken(): string | null {
  return localStorage.getItem(TOKEN_KEY)
}

export function isValidTokenShape(token: string): boolean {
  return /^hf_[A-Za-z0-9]+$/.test(token.trim())
}

export function setToken(token: string): void {
  localStorage.setItem(TOKEN_KEY, token.trim())
  resetClient()
  window.dispatchEvent(new Event(QUOTA_EVENT))
}

export function clearToken(): void {
  localStorage.removeItem(TOKEN_KEY)
  resetClient()
  window.dispatchEvent(new Event(QUOTA_EVENT))
}
