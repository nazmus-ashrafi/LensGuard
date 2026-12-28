/** Number formatting shared by the Report and its components. */

export function signed(value: number | null | undefined) {
  if (value === null || value === undefined) return "—"
  // More digits for a number that would otherwise look like zero, up to six.
  const digits = [2, 3, 4, 5, 6].find((d) => Number(value.toFixed(d)) !== 0) ?? 2
  return `${value >= 0 ? "+" : ""}${value.toFixed(digits)}`
}

export function pct(value: number | null | undefined) {
  return value === null || value === undefined ? "—" : `${(value * 100).toFixed(0)}%`
}

/** The whole-image count behind a frozen rate, so a percentage is shown with its denominator. */
export function count(rate: number | null, n: number): number | null {
  return rate === null ? null : Math.round(rate * n)
}
