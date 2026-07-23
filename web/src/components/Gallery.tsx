import type { GalleryItem } from "@/lib/api"

// Images load directly from their URLs (Space-served or public GCS) — never proxied
// through the backend, whose GPU seconds are for inference, not for serving files.
export function Gallery({ items, empty }: { items: GalleryItem[]; empty?: string }) {
  if (!items.length) {
    return <p className="text-sm text-muted-foreground">{empty ?? "Nothing here yet."}</p>
  }
  return (
    <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-4">
      {items.map((item, i) => (
        <figure key={`${item.url}-${i}`} className="min-w-0">
          <img
            src={item.url}
            alt={item.caption || "generated asset"}
            loading="lazy"
            className="aspect-square w-full rounded-md border border-border object-cover"
          />
          {item.caption && (
            <figcaption className="mt-1 truncate text-xs text-muted-foreground" title={item.caption}>
              {item.caption}
            </figcaption>
          )}
        </figure>
      ))}
    </div>
  )
}
