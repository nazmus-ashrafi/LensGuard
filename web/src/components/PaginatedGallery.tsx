import { useState } from "react"
import type { GalleryItem } from "@/lib/api"
import { Gallery } from "@/components/Gallery"
import { PaginationControls } from "@/components/PaginationControls"

export function PaginatedGallery({
  items,
  pageSize = 12,
  empty,
}: {
  items: GalleryItem[]
  pageSize?: number
  empty?: string
}) {
  const [page, setPage] = useState(1)

  const pageCount = Math.max(1, Math.ceil(items.length / pageSize))
  // Clamp rather than store a corrected page: the list can shrink under us on a refresh.
  const current = Math.min(page, pageCount)
  const start = (current - 1) * pageSize
  const visible = items.slice(start, start + pageSize)

  return (
    <div className="space-y-4">
      <Gallery items={visible} empty={empty} />

      {items.length > 0 && (
        <p className="text-xs text-muted-foreground">
          Showing {start + 1}–{Math.min(start + pageSize, items.length)} of {items.length}
        </p>
      )}

      <PaginationControls current={current} pageCount={pageCount} onChange={setPage} />
    </div>
  )
}
