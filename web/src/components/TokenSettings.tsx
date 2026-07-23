import { useState } from "react"
import { getToken, setToken, clearToken, isValidTokenShape } from "@/lib/token"
import { getClient } from "@/lib/client"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"

export function TokenSettings({ className }: { className?: string }) {
  const [signedIn, setSignedIn] = useState(() => Boolean(getToken()))
  const [open, setOpen] = useState(false)
  const [value, setValue] = useState("")
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  async function onSave() {
    setError(null)
    if (!isValidTokenShape(value)) {
      setError("That doesn't look like a Hugging Face token (they start with hf_).")
      return
    }
    setBusy(true)
    setToken(value) // resets the client so the next connect uses this token
    try {
      await getClient() // reconnect now to catch an unusable token early
      setSignedIn(true)
      setValue("")
      setOpen(false)
    } catch {
      clearToken()
      setError("Couldn't connect with that token. Check it's valid and try again.")
    } finally {
      setBusy(false)
    }
  }

  function onClear() {
    clearToken()
    setSignedIn(false)
    setError(null)
  }

  if (signedIn) {
    return (
      <div className={className}>
        <div className="flex items-center justify-between gap-2 text-sm">
          <span className="text-muted-foreground">Using your Hugging Face quota.</span>
          <Button variant="outline" size="sm" onClick={onClear}>
            Sign out
          </Button>
        </div>
      </div>
    )
  }

  if (!open) {
    return (
      <div className={className}>
        <Tooltip>
          <TooltipTrigger asChild>
            <button
              type="button"
              className="text-sm font-medium text-primary underline-offset-2 hover:underline"
              onClick={() => setOpen(true)}
            >
              Use your own Hugging Face token for more quota →
            </button>
          </TooltipTrigger>
          <TooltipContent className="max-w-xs text-left">
            <p className="font-medium">How to get a token</p>
            <ol className="mt-1 list-decimal space-y-0.5 pl-4">
              <li>Open huggingface.co/settings/tokens (sign in if needed).</li>
              <li>Create new token → type <span className="font-medium">Read</span> (or Fine-grained).</li>
              <li>Copy it and paste it here. It's stored only in this browser.</li>
            </ol>
          </TooltipContent>
        </Tooltip>
      </div>
    )
  }

  return (
    <div className={className}>
      <div className="space-y-2">
        <Input
          type="password"
          placeholder="hf_..."
          value={value}
          autoComplete="off"
          onChange={(e) => setValue(e.target.value)}
        />
        <div className="flex gap-2">
          <Button size="sm" onClick={onSave} disabled={busy}>
            {busy ? "Checking…" : "Save token"}
          </Button>
          <Button
            size="sm"
            variant="ghost"
            onClick={() => {
              setOpen(false)
              setError(null)
            }}
          >
            Cancel
          </Button>
        </div>
        {error && <p className="text-xs text-destructive">{error}</p>}
        <p className="text-xs text-muted-foreground">
          Raises your quota to 5 min/day. Create one at{" "}
          <a
            href="https://huggingface.co/settings/tokens"
            target="_blank"
            rel="noreferrer"
            className="text-primary underline-offset-2 hover:underline"
          >
            huggingface.co/settings/tokens
          </a>{" "}
          — a fine-grained, read-scoped token is enough. It's stored in this browser's
          localStorage (any script on this page could read it), so use a revocable token and
          sign out on a shared machine.
        </p>
      </div>
    </div>
  )
}
