import { useState } from "react"
import { putNote } from "@/lib/api"
import { Button } from "@/components/ui/button"
import { Textarea } from "@/components/ui/textarea"

/**
 * A human's comment on one image.
 *
 * A failure tag says which bucket; a comment says what a photographer should change. In
 * this repo's own corpus the notes were the most actionable thing the labelling produced,
 * which is why they get a first-class place rather than a tooltip.
 *
 * Writing one never touches the verdict, the blindness record, or the cached bake-off —
 * it changes what a human said *about* an image, not what they decided.
 */
export function NoteEditor({
  sampleId,
  note,
  onSaved,
}: {
  sampleId: string
  note: string | null
  onSaved: (note: string | null) => void
}) {
  const [editing, setEditing] = useState(false)
  const [draft, setDraft] = useState(note ?? "")
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState<string | null>(null)

  async function save() {
    setSaving(true)
    setError(null)
    try {
      await putNote(sampleId, draft)
      onSaved(draft.trim() || null)
      setEditing(false)
    } catch (e) {
      setError(e instanceof Error ? e.message : "Couldn't save that comment.")
    } finally {
      setSaving(false)
    }
  }

  if (!editing) {
    return (
      <button
        type="button"
        onClick={() => {
          setDraft(note ?? "")
          setEditing(true)
        }}
        className="group block w-full text-left"
      >
        {note ? (
          <span className="text-xs italic leading-snug text-muted-foreground group-hover:text-foreground">
            “{note}”
          </span>
        ) : (
          <span className="text-xs text-muted-foreground/50 group-hover:text-muted-foreground">
            + add a comment
          </span>
        )}
      </button>
    )
  }

  return (
    <div className="space-y-1.5">
      <Textarea
        autoFocus
        rows={2}
        value={draft}
        maxLength={2000}
        onChange={(e) => setDraft(e.target.value)}
        placeholder="No clouds to be seen, but the fine-tuned model preserves the product identity."
        className="text-xs"
        onKeyDown={(e) => {
          // Enter saves, Shift+Enter newlines, Escape abandons. A comment is a sentence,
          // so the common case should not need the mouse.
          if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault()
            void save()
          }
          if (e.key === "Escape") setEditing(false)
        }}
      />
      <div className="flex items-center gap-2">
        <Button size="sm" onClick={() => void save()} disabled={saving}>
          {saving ? "Saving…" : "Save"}
        </Button>
        <Button size="sm" variant="ghost" onClick={() => setEditing(false)}>
          Cancel
        </Button>
        <span className="text-[11px] text-muted-foreground">Enter saves · Esc cancels</span>
      </div>
      {error && <p className="text-xs text-destructive">{error}</p>}
    </div>
  )
}
