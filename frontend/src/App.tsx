import { BrowserRouter, Routes, Route } from "react-router-dom"
import { Layout } from "@/components/Layout"
import { Model } from "@/pages/Model"
import { Dataset } from "@/pages/Dataset"
import { Generate } from "@/pages/Generate"
import { Failures } from "@/pages/Failures"
import { Calibration } from "@/pages/Calibration"
import { Calibrate } from "@/pages/Calibrate"

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route element={<Layout />}>
          <Route index element={<Model />} />
          <Route path="dataset" element={<Dataset />} />
          <Route path="generate" element={<Generate />} />
          <Route path="calibration" element={<Calibration />} />
          <Route path="failures" element={<Failures />} />

          {/* Owner-only. `import.meta.env.DEV` is replaced with a literal at build time and
              the branch is dropped, so /calibrate does NOT exist in the deployed bundle.
              This has to be a build-time guard rather than a hidden link: React ships to
              Vercel on the 22nd, so "nobody will find it" stops being a safety property.
              Unvetted labels would move the bar the whole product rests on. */}
          {import.meta.env.DEV && <Route path="calibrate" element={<Calibrate />} />}
        </Route>
      </Routes>
    </BrowserRouter>
  )
}
