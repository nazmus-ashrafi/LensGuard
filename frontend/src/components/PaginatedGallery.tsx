import { useState } from "react"
import type { GalleryItem } from "@/lib/api"
import { Gallery } from "@/components/Gallery"
import {
  Pagination,
  PaginationContent,
  PaginationEllipsis,
  PaginationItem,
  PaginationLink,
  PaginationNext,
  PaginationPrevious,
} from "@/components/ui/pagination"

/** Page numbers to render: all of them when there are few, otherwise first, a window
 *  around the current page, and last — with ellipses standing in for the gaps. */
function pageNumbers(current: number, total: number): (number | "gap")[] {
  if (total <= 7) return Array.from({ length: total }, (_, i) => i + 1)
  const window = [current - 1, current, current + 1].filter((p) => p > 1 && p < total)
  const out: (number | "gap")[] = [1]
  if (window[0] > 2) out.push("gap")
  out.push(...window)
  if (window[window.length - 1] < total - 1) out.push("gap")
  out.push(total)
  return out
}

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

  const go = (to: number) => (e: React.MouseEvent) => {
    e.preventDefault() // anchors keep keyboard focus; navigation is state, not a URL
    setPage(Math.min(Math.max(1, to), pageCount))
  }

  return (
    <div className="space-y-4">
      <Gallery items={visible} empty={empty} />

      {items.length > 0 && (
        <p className="text-xs text-muted-foreground">
          Showing {start + 1}–{Math.min(start + pageSize, items.length)} of {items.length}
        </p>
      )}

      {pageCount > 1 && (
        <Pagination>
          <PaginationContent>
            <PaginationItem>
              <PaginationPrevious
                href="#"
                onClick={go(current - 1)}
                aria-disabled={current === 1}
                className={current === 1 ? "pointer-events-none opacity-50" : undefined}
              />
            </PaginationItem>

            {pageNumbers(current, pageCount).map((p, i) =>
              p === "gap" ? (
                <PaginationItem key={`gap-${i}`}>
                  <PaginationEllipsis />
                </PaginationItem>
              ) : (
                <PaginationItem key={p}>
                  <PaginationLink href="#" isActive={p === current} onClick={go(p)}>
                    {p}
                  </PaginationLink>
                </PaginationItem>
              ),
            )}

            <PaginationItem>
              <PaginationNext
                href="#"
                onClick={go(current + 1)}
                aria-disabled={current === pageCount}
                className={current === pageCount ? "pointer-events-none opacity-50" : undefined}
              />
            </PaginationItem>
          </PaginationContent>
        </Pagination>
      )}
    </div>
  )
}
