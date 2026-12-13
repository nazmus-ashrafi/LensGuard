import { useState } from "react"
import { Moon, Sun } from "lucide-react"
import { Button } from "@/components/ui/button"
import { saveTheme } from "@/lib/theme"

export function ThemeToggle() {
  const [isDark, setIsDark] = useState(() => document.documentElement.classList.contains("dark"))
  const label = isDark ? "Switch to light mode" : "Switch to dark mode"

  function toggleTheme() {
    saveTheme(isDark ? "light" : "dark")
    setIsDark(!isDark)
  }

  return (
    <Button type="button" variant="outline" size="icon" aria-label={label} title={label} onClick={toggleTheme}>
      {isDark ? <Sun aria-hidden="true" /> : <Moon aria-hidden="true" />}
    </Button>
  )
}
