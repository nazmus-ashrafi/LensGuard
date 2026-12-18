import { Link } from "react-router-dom"
import { EmptyState } from "@/components/PageState"

export function NotFound() {
  return (
    <EmptyState title="That page doesn’t exist.">
      The URL doesn’t match any screen.{" "}
      <Link to="/" className="font-medium underline underline-offset-2">
        Return to Studio
      </Link>
      .
    </EmptyState>
  )
}
