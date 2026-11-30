import { CheckCircle2, CircleDashed, Loader2 } from "lucide-react"
import { Link } from "react-router-dom"
import { AucText, CardSkeleton, MetricCard, PageHeader, Section, SplitBadge, StatusPill } from "@/components/common"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { useStatus } from "@/lib/api"
import { duration, num, pct, signed } from "@/lib/format"
import type { JobMeta } from "@/lib/types"
import { cn } from "@/lib/utils"

const STEP_JOBS: Record<string, string[]> = {
  "1": ["cohort"], "2": ["extract"], "3": ["train1", "overfit1"], "4a": ["tracks"], "4b": ["embed"], "4c": ["train2", "overfit2"],
}

function keyMetric(j: JobMeta): string {
  const m = j.metrics ?? {}
  const r = m.result as { auc_diff?: number; auc_tracker?: number } | undefined
  if (r?.auc_diff !== undefined) return `tracker ${r.auc_tracker?.toFixed(3)} · Δ ${signed(r.auc_diff)}`
  if (typeof m.best_val_auc === "number") return `best val AUC ${m.best_val_auc.toFixed(3)}`
  if (typeof m.final_loss === "number") return `final loss ${m.final_loss.toFixed(3)} · ${m.verdict}`
  if (typeof m.median_mm === "number") return `median ${m.median_mm} mm`
  if (typeof m.gb === "number") return `${m.done}/${m.total} · ${m.gb} GB`
  return ""
}

export function RecentRuns({ jobs }: { jobs: JobMeta[] }) {
  if (!jobs.length) return <p className="text-sm text-muted-foreground">No jobs yet. Start one from the Stage 1 / Stage 2 pages.</p>
  return (
    <Table>
      <TableHeader>
        <TableRow><TableHead>Job</TableHead><TableHead>Status</TableHead><TableHead>Started</TableHead><TableHead>Duration</TableHead><TableHead>Key metric</TableHead></TableRow>
      </TableHeader>
      <TableBody>
        {jobs.map((j) => (
          <TableRow key={j.id}>
            <TableCell><span className="font-medium">{j.type}</span> <span className="font-mono text-[11px] text-muted-foreground">{j.id}</span></TableCell>
            <TableCell><StatusPill status={j.status} /></TableCell>
            <TableCell className="tabular text-muted-foreground">{j.start ?? "—"}</TableCell>
            <TableCell className="tabular">{duration(j.seconds)}</TableCell>
            <TableCell className="tabular">{keyMetric(j)}</TableCell>
          </TableRow>
        ))}
      </TableBody>
    </Table>
  )
}

export default function Overview() {
  const { data, isLoading } = useStatus()
  if (isLoading || !data) return <div className="grid gap-4 md:grid-cols-3"><CardSkeleton /><CardSkeleton /><CardSkeleton /></div>
  const running = new Set([data.lanes.data.type, data.lanes.compute.type].filter(Boolean))
  const s1 = data.headline.stage1
  const s2 = data.headline.stage2
  return (
    <>
      <PageHeader title="Overview" description="Where the pipeline stands, from the files on disk." />

      <ol className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-6">
        {data.steps.map((s) => {
          const busy = STEP_JOBS[s.key]?.some((t) => running.has(t))
          return (
            <li key={s.key}>
              <Link to={s.page} className={cn("flex h-full flex-col gap-1 rounded-lg border p-3 text-sm transition-colors hover:bg-accent",
                s.exists ? "border-success/40" : "border-dashed")}>
                <span className="flex items-center gap-1.5 font-medium">
                  {busy ? <Loader2 className="size-4 animate-spin text-sky-600" /> : s.exists ? <CheckCircle2 className="size-4 text-success" /> : <CircleDashed className="size-4 text-muted-foreground" />}
                  {s.label}
                </span>
                <span className="text-[11px] text-muted-foreground">{busy ? "running…" : s.exists ? s.updated : "not run yet"}</span>
                <span className="truncate font-mono text-[10px] text-muted-foreground">{s.file}</span>
              </Link>
            </li>
          )
        })}
      </ol>

      <div className="grid gap-4 md:grid-cols-3">
        <MetricCard title="Stage 1 · AUC cancer vs benign" footer={s1 ? `${s1.n_cancer ?? ""} cancers · 95% CI, patients resampled · ${s1.source}` : "Run step3_evaluate or the Evaluate tab"}>
          {s1 ? <AucText v={s1} split={s1.split} big /> : "—"}
        </MetricCard>
        <MetricCard title="Stage 2 · best Δ (tracker − Stage 1)" footer={s2 ? `setting ${s2.setting} · 95% CI ${signed(s2.lo)} to ${signed(s2.hi)}` : "No tracker results yet (step 4c)"}>
          {s2 ? <span className="inline-flex items-baseline gap-2"><span className="text-2xl font-semibold">{signed(s2.diff)}</span><SplitBadge split={s2.split} /></span> : "—"}
        </MetricCard>
        <MetricCard title="Data" footer={`${num(data.counts.cohort)} in the cohort`}>
          <div className="grid grid-cols-3 gap-2 text-base">
            <div><div className="text-xl font-semibold">{num(data.counts.total)}</div><div className="text-[11px] font-normal text-muted-foreground">patients</div></div>
            <div><div className="text-xl font-semibold">{num(data.counts.stage1_valid)}</div><div className="text-[11px] font-normal text-muted-foreground">Stage 1 valid</div></div>
            <div><div className="text-xl font-semibold">{num(data.counts.stage2_valid)}</div><div className="text-[11px] font-normal text-muted-foreground">Stage 2 valid</div></div>
          </div>
        </MetricCard>
      </div>

      {Object.keys(data.eyecheck).length > 0 && (
        <Section title="Eye check · blob finder hit rate" description="Share of patches where the red + sits on the right lesion, marked by hand (Stage 1 → Data)">
          <div className="flex flex-wrap gap-6 text-sm">
            {Object.entries(data.eyecheck).map(([k, v]) => (
              <div key={k}><span className="text-muted-foreground">{k}</span> <b className="tabular">{pct(v?.hit_rate)}</b> <span className="text-xs text-muted-foreground">of {v?.n} · {v?.updated}</span></div>
            ))}
          </div>
        </Section>
      )}

      <Section title="Recent runs" description="The last 5 jobs">
        <RecentRuns jobs={data.recent} />
      </Section>
    </>
  )
}
