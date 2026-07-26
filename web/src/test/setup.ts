/**
 * Test setup. Deliberately thin — see web/AGENTS.md § Testing for what is in scope.
 *
 * `cleanup` after each test is the only global behaviour: without it a keyboard test's
 * `window` listener survives into the next test, and a stray listener that quietly writes
 * a label is exactly the bug class this suite exists to catch. A test harness that can
 * produce that failure itself cannot be trusted to report it.
 */

import { cleanup } from "@testing-library/react"
import { afterEach } from "vitest"

afterEach(cleanup)
