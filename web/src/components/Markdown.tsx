import ReactMarkdown from "react-markdown"
import remarkGfm from "remark-gfm"
import { cn } from "@/lib/utils"

// Faithfully renders the markdown the backend endpoints return (provenance, brief, reject
// status). remark-gfm handles the trends table; the `prose` class styles it. Rendering the
// backend's own copy keeps one source of truth for that wording rather than duplicating it.
export function Markdown({ children, className }: { children: string; className?: string }) {
  return (
    <div className={cn("prose prose-sm max-w-none dark:prose-invert", className)}>
      <ReactMarkdown remarkPlugins={[remarkGfm]}>{children}</ReactMarkdown>
    </div>
  )
}
