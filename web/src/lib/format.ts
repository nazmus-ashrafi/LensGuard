/** Number formatting shared by the Report and its components. */

export function signed(value: number | null | undefined) {
  return value === null || value === undefined ? "—" : `${value >= 0 ? "+" : ""}${value.toFixed(2)}`
}

export function pct(value: number | null | undefined) {
  return value === null || value === undefined ? "—" : `${(value * 100).toFixed(0)}%`
}

/** The whole-image count behind a frozen rate, so a percentage is shown with its denominator. */
export function count(rate: number | null, n: number): number | null {
  return rate === null ? null : Math.round(rate * n)
}
