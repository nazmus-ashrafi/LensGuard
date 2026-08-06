import { Link } from "react-router-dom"
import { EmptyState } from "@/components/PageState"

/**
 * An unknown path. Rendered inside the shell (so the nav is still there to leave by) rather
 * than a blank main area, and it *says* the route is wrong instead of silently redirecting —
 * a silent redirect would hide a typo'd URL or a stale bookmark.
 */
export function NotFound() {
  return (
    <EmptyState title="That page doesn’t exist.">
      The URL doesn’t match any screen.{" "}
      <Link to="/" className="font-medium underline underline-offset-2">
        Go to the report
      </Link>
      .
    </EmptyState>
  )
}
