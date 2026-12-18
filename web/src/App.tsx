import { BrowserRouter, Routes, Route } from "react-router-dom"
import { ErrorNote } from "@/components/ErrorNote"
import { Layout } from "@/components/Layout"
import { LoadingState } from "@/components/PageState"
import { getProject, type Project } from "@/lib/api"
import { useAsync } from "@/lib/useAsync"
import { Label } from "@/pages/Label"
import { NotFound } from "@/pages/NotFound"
import { Report } from "@/pages/Report"

function projectScreen(project: Project | null, error: string | null) {
  if (error) return <ErrorNote title="Could not load the project." error={error} />
  if (!project) return <LoadingState label="Reading the project…" />
  if (project.screen === "label") return <Label />
  if (project.screen === "report") return <Report project={project} />
  return <ErrorNote error="The server did not specify a valid Studio screen." title="Unknown screen" />
}

export default function App() {
  const { data: project, error } = useAsync(getProject)

  return (
    <BrowserRouter>
      <Routes>
        <Route element={<Layout project={project} />}>
          <Route index element={projectScreen(project, error)} />
          <Route path="*" element={<NotFound />} />
        </Route>
      </Routes>
    </BrowserRouter>
  )
}
