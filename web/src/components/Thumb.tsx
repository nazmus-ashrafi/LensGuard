import { imageUrl } from "@/lib/api"
import { HoverCard, HoverCardContent, HoverCardTrigger } from "@/components/ui/hover-card"

/**
 * A small image that shows the real one on hover.
 *
 * There is no thumbnail pipeline — the local server sends the original — so a 44px cell
 * downloads the full PNG. `loading="lazy"` keeps that off the critical path and makes the
 * hover preview free, because the bytes have already arrived.
 */
export function Thumb({ sampleId, alt, side = "right" }: {
  sampleId: string
  alt: string
  side?: "left" | "right"
}) {
  const src = imageUrl(sampleId)
  return (
    <HoverCard openDelay={120} closeDelay={80}>
      <HoverCardTrigger asChild>
        <img
          src={src}
          alt={alt}
          loading="lazy"
          className="h-11 w-11 cursor-zoom-in rounded border border-border object-cover"
        />
      </HoverCardTrigger>
      {/* Opens away from the row's own data — that data is what the reader is comparing
          the image against, so covering it defeats the point of the preview. */}
      <HoverCardContent side={side} align="center" className="w-80 p-1">
        <img src={src} alt={alt} className="w-full rounded" />
      </HoverCardContent>
    </HoverCard>
  )
}
