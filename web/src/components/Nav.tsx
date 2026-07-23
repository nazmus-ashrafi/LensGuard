import { NavLink } from "react-router-dom"
import { cn } from "@/lib/utils"

const LINKS = [
  { to: "/", label: "The model", end: true },
  { to: "/dataset", label: "Dataset", end: false },
  { to: "/generate", label: "Generate", end: false },
  { to: "/calibration", label: "Calibration", end: false },
  { to: "/failures", label: "Failure pool", end: false },
]

export function Nav() {
  return (
    <nav className="flex flex-wrap gap-1">
      {LINKS.map((link) => (
        <NavLink
          key={link.to}
          to={link.to}
          end={link.end}
          className={({ isActive }) =>
            cn(
              "rounded-md px-3 py-1.5 text-sm font-medium transition-colors",
              isActive
                ? "bg-accent text-accent-foreground"
                : "text-muted-foreground hover:text-foreground hover:bg-accent/50",
            )
          }
        >
          {link.label}
        </NavLink>
      ))}
    </nav>
  )
}
