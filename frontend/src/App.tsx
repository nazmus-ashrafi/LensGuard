import { BrowserRouter, Routes, Route } from "react-router-dom"
import { Layout } from "@/components/Layout"
import { Model } from "@/pages/Model"
import { Dataset } from "@/pages/Dataset"
import { Generate } from "@/pages/Generate"
import { Failures } from "@/pages/Failures"

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route element={<Layout />}>
          <Route index element={<Model />} />
          <Route path="dataset" element={<Dataset />} />
          <Route path="generate" element={<Generate />} />
          <Route path="failures" element={<Failures />} />
        </Route>
      </Routes>
    </BrowserRouter>
  )
}
