import { ArrowLeft, ChevronRight } from "lucide-react"
import { Link, useLocation } from "react-router-dom"
import { LabelBadge, SeenInTraining, SplitBadge } from "@/components/common"
import { Button } from "@/components/ui/button"
import type { RegistryRow } from "@/lib/types"

/** "← Patients  Participant 100158  ●cancer  test  ✓ not seen in training" + Run pipeline. */
export function PatientHeader({ pid, r }: { pid: number; r: RegistryRow | null }) {
  const from = (useLocation().state as { from?: string } | null)?.from ?? ""
  return (
    <div className="space-y-3">
      <Link to={`/patients${from}`} className="inline-flex items-center gap-1 text-xs text-muted-foreground hover:text-foreground">
        <ArrowLeft className="size-3.5" /> Patients
      </Link>
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
          <h1 className="text-xl font-semibold tracking-tight">
            Participant <span className="tabular">{pid}</span>
          </h1>
          {r && (
            <>
              <LabelBadge cancer={r.cancer} role={r.cohort_role} />
              <SplitBadge split={r.split} />
              {r.cohort_role === "—" && <span className="text-xs text-muted-foreground">not in cohort</span>}
              <SeenInTraining seen={r.seen_in_training} />
            </>
          )}
        </div>
        <Button asChild size="sm">
          <Link to={`/run?pid=${pid}`}>Run pipeline on this patient <ChevronRight /></Link>
        </Button>
      </div>
    </div>
  )
}
