import { BrowserRouter, Routes, Route } from "react-router-dom"
import { Layout } from "@/components/Layout"
import { Report } from "@/pages/Report"

/**
 * Two screens in v1 — Report and Label — because they are the two that cannot be a CLI.
 * The Label screen lands with P3.4; until then the Studio is a report viewer.
 *
 * The demo app's pages (Model / Dataset / Generate / Failures / Calibration) were skins
 * over a Gradio backend that no longer exists, and are removed rather than left routed to
 * a transport that is gone.
 */
export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route element={<Layout />}>
          <Route index element={<Report />} />
          <Route path="report" element={<Report />} />
        </Route>
      </Routes>
    </BrowserRouter>
  )
}
