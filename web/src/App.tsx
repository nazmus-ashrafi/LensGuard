import { BrowserRouter, Routes, Route } from "react-router-dom"
import { Layout } from "@/components/Layout"
import { Report } from "@/pages/Report"
import { Dataset } from "@/pages/Dataset"
import { Failures } from "@/pages/Failures"
import { Label } from "@/pages/Label"
import { NotFound } from "@/pages/NotFound"

/**
 * Three screens read the ledger; Label is the one that writes to it.
 *
 * The demo app's Model and Generate pages are gone rather than routed: there is no promoted
 * model and no generation in v1, so both would be a nav item leading to an explanation of
 * why there is nothing there.
 */
export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route element={<Layout />}>
          <Route index element={<Report />} />
          <Route path="report" element={<Report />} />
          <Route path="label" element={<Label />} />
          <Route path="dataset" element={<Dataset />} />
          <Route path="failures" element={<Failures />} />
          <Route path="*" element={<NotFound />} />
        </Route>
      </Routes>
    </BrowserRouter>
  )
}
