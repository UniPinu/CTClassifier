import { lazy, Suspense } from "react"
import { BrowserRouter, Route, Routes } from "react-router-dom"
import { CardSkeleton } from "@/components/common"
import { Layout } from "@/components/layout/Layout"
import Overview from "@/pages/Overview"

const Patients = lazy(() => import("@/pages/Patients"))
const PatientDetail = lazy(() => import("@/pages/PatientDetail"))
const Stage1 = lazy(() => import("@/pages/Stage1"))
const Stage2 = lazy(() => import("@/pages/Stage2"))
const Run = lazy(() => import("@/pages/Run"))

export default function App() {
  return (
    <BrowserRouter>
      <Suspense fallback={<CardSkeleton rows={6} />}>
        <Routes>
          <Route element={<Layout />}>
            <Route index element={<Overview />} />
            <Route path="patients" element={<Patients />} />
            <Route path="patients/:pid" element={<PatientDetail />} />
            <Route path="stage1" element={<Stage1 />} />
            <Route path="stage2" element={<Stage2 />} />
            <Route path="run" element={<Run />} />
            <Route path="*" element={<p className="text-sm text-muted-foreground">Page not found.</p>} />
          </Route>
        </Routes>
      </Suspense>
    </BrowserRouter>
  )
}
