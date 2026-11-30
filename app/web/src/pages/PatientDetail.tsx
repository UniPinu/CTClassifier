import { useParams } from "react-router-dom"
import { CardSkeleton } from "@/components/common"
import { PatchesCard, TracksCard } from "@/components/patients/ImagesCards"
import { ModelScores } from "@/components/patients/ModelScores"
import { BoxesCard, NoduleTable } from "@/components/patients/NoduleTable"
import { OutcomeCard } from "@/components/patients/OutcomeCard"
import { PatientHeader } from "@/components/patients/PatientHeader"
import { ScanPreview } from "@/components/patients/ScanPreview"
import { Timeline } from "@/components/patients/Timeline"
import { ApiError, usePatient } from "@/lib/api"

export default function PatientDetail() {
  const { pid: raw } = useParams()
  const pid = raw && /^\d+$/.test(raw) ? Number(raw) : null
  const { data: d, isLoading, error, dataUpdatedAt } = usePatient(pid)

  if (pid === null) return <p className="text-sm text-muted-foreground">“{raw}” is not a participant id.</p>

  if (error) {
    const notFound = error instanceof ApiError && error.status === 404
    return (
      <>
        <PatientHeader pid={pid} r={null} />
        <p className="text-sm text-muted-foreground">
          {notFound ? `Participant ${pid} is not in the registry (no NLST CT series).` : `Could not load this patient: ${error.message}`}
        </p>
      </>
    )
  }

  if (isLoading || !d) {
    return (
      <>
        <PatientHeader pid={pid} r={null} />
        <div className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_minmax(0,2fr)]"><CardSkeleton rows={6} /><CardSkeleton rows={5} /></div>
        <CardSkeleton rows={3} />
        <div className="grid gap-4 lg:grid-cols-2"><CardSkeleton rows={4} /><CardSkeleton rows={4} /></div>
      </>
    )
  }

  const r = d.registry
  const years = [...new Set([0, 1, 2, ...d.timeline.map((t) => t.study_yr)])].sort((a, b) => a - b)
  return (
    <>
      <PatientHeader pid={pid} r={r} />
      <div className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_minmax(0,2fr)]">
        <OutcomeCard o={d.outcome} />
        <Timeline screens={d.timeline} outcome={d.outcome} anchorYear={r.anchor_year} />
      </div>
      <NoduleTable nodules={d.nodules} />
      <BoxesCard boxes={d.boxes} timeline={d.timeline} />
      <div className="grid gap-4 lg:grid-cols-2">
        <PatchesCard patches={d.patches} r={r} />
        <TracksCard tracks={d.tracks} r={r} years={years} />
      </div>
      <ModelScores r={r} patches={d.patches} tracks={d.tracks} />
      <ScanPreview pid={pid} screens={d.timeline} previews={d.previews} version={dataUpdatedAt} />
    </>
  )
}
