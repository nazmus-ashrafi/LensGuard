type Theme = "dark" | "light"

const storageKey = "lensguard-theme"

export function readTheme(): Theme {
  try {
    if (localStorage.getItem(storageKey) === "light") return "light"
  } catch {
    // Storage can be disabled by the browser. Start in the existing default.
  }
  return "dark"
}

export function applyTheme(theme: Theme) {
  document.documentElement.classList.toggle("dark", theme === "dark")
}

export function saveTheme(theme: Theme) {
  applyTheme(theme)
  try {
    localStorage.setItem(storageKey, theme)
  } catch {
    // The toggle still works for this page when storage is unavailable.
  }
}
