import { expect, it } from "vitest"
import { signed } from "./format"

it.each([
  [null, "—"], [0, "+0.00"], [0.6667, "+0.67"], [-0.48, "-0.48"],
  [0.0041, "+0.004"], [-0.0041, "-0.004"], [0.00032, "+0.0003"], [1e-17, "+0.00"],
])("shows %s as %s", (value, shown) => {
  expect(signed(value)).toBe(shown)
})
