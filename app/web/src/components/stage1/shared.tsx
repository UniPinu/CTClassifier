import { useQueries } from "@tanstack/react-query"
import { useState, type ReactNode } from "react"
import { CircleDashed } from "lucide-react"
import { JobButton } from "@/components/jobs/JobButton"
import { JobCard } from "@/components/jobs/LogView"
import { api } from "@/lib/api"
import type { Stage1Run, Stage1RunDetail } from "@/lib/types"

/** Short, human name for a run id. */
export function runLabel(r: Pick<Stage1Run, "id" | "source"> | string): string {
  const id = typeof r === "string" ? r : r.id
  if (id === "stage1_final") return "Stage 1 final (frozen)"
  const legacy = id.match(/^legacy-(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})/)
  if (legacy) return `dashboard ${legacy[2]}-${legacy[3]} ${legacy[4]}:${legacy[5]}`
  const app = id.match(/^(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})\d{2}-train1/)
  if (app) return `app ${app[2]}-${app[3]} ${app[4]}:${app[5]}`
  return id
}

/** Runs sorted oldest first (null dates last). */
export function byDate(runs: Stage1Run[]): Stage1Run[] {
  return [...runs].sort((a, b) => (a.date ?? "9999").localeCompare(b.date ?? "9999"))
}

/** The finished, non-frozen run just before `current` (or the latest finished one when current is live / unknown). */
export function previousRun(runs: Stage1Run[], currentId: string | null, live: boolean): Stage1Run | null {
  const done = byDate(runs.filter((r) => r.source !== "frozen" && r.status === "done" && r.id !== currentId))
  if (live || !currentId) return done.at(-1) ?? null
  const cur = runs.find((r) => r.id === currentId)
  if (!cur?.date) return done.at(-1) ?? null
  const before = done.filter((r) => (r.date ?? "") < cur.date!)
  return before.at(-1) ?? null
}

/** ln2 · 2N−/N: the loss of a model that knows nothing, with pos_weight = N−/N+. */
export function lossBaseline(n: number | null | undefined, nCancer: number | null | undefined): number | null {
  if (!n || nCancer === null || nCancer === undefined) return null
  return (Math.LN2 * 2 * (n - nCancer)) / n
}

export function mean(xs: number[]): number | null {
  return xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : null
}

/** Run details for several runs at once (same cache keys as useStage1Run). */
export function useRunDetails(ids: string[]) {
  return useQueries({
    queries: ids.map((id) => ({
      queryKey: [`/stage1/runs/${id}`],
      queryFn: () => api<Stage1RunDetail>(`/stage1/runs/${id}`),
      staleTime: 60_000,
    })),
  })
}

export function download(name: string, text: string, type = "application/json") {
  const url = URL.createObjectURL(new Blob([text], { type }))
  const a = document.createElement("a")
  a.href = url
  a.download = name
  a.click()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}

/** Empty state that names the producing step, offers its job, and shows the job's live log once started. */
export function JobEmptyState({ message, job, args, label }: { message: ReactNode; job: string; args?: Record<string, unknown>; label: string }) {
  const [jobId, setJobId] = useState<string | null>(null)
  return (
    <div className="space-y-3">
      <div className="flex flex-col items-start gap-3 rounded-lg border border-dashed p-4 text-sm text-muted-foreground">
        <span className="flex items-center gap-2"><CircleDashed className="size-4 shrink-0" /> {message}</span>
        <JobButton job={job} args={args} size="sm" variant="outline" onStarted={setJobId}>{label}</JobButton>
      </div>
      {jobId && <JobCard jobId={jobId} title={label} logClassName="h-32" />}
    </div>
  )
}

/** A small stat: label above, value below. */
export function Stat({ label, children, hint }: { label: ReactNode; children: ReactNode; hint?: ReactNode }) {
  return (
    <div className="min-w-0 rounded-lg border px-3 py-2">
      <div className="text-xs text-muted-foreground">{label}</div>
      <div className="tabular truncate text-base font-semibold">{children}</div>
      {hint && <div className="truncate text-[11px] text-muted-foreground">{hint}</div>}
    </div>
  )
}
