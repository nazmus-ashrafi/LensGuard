import { useEffect, useState } from "react"
import { getQuotaState, QUOTA_EVENT, type QuotaState } from "@/lib/quota"

// Re-reads the quota ledger on mount, whenever a generation or measurement fires the event,
// on cross-tab storage changes, and once a minute so the reset countdown stays live.
export function useQuota(): QuotaState {
  const [state, setState] = useState<QuotaState>(() => getQuotaState())

  useEffect(() => {
    const update = () => setState(getQuotaState())
    window.addEventListener(QUOTA_EVENT, update)
    window.addEventListener("storage", update)
    const id = window.setInterval(update, 60_000)
    return () => {
      window.removeEventListener(QUOTA_EVENT, update)
      window.removeEventListener("storage", update)
      window.clearInterval(id)
    }
  }, [])

  return state
}
