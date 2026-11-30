import { Square } from "lucide-react"
import { useEffect, useRef, useState } from "react"
import { CardSkeleton, EmptyState, KindDot, KV, Section, StatusPill } from "@/components/common"
import { JobButton } from "@/components/jobs/JobButton"
import { JobCard } from "@/components/jobs/LogView"
import { Button } from "@/components/ui/button"
import { Progress } from "@/components/ui/progress"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { useJobs, useStage1Data, useStopJob } from "@/lib/api"
import { KIND } from "@/lib/colors"
import { num, pct } from "@/lib/format"
import { useJobEvents } from "@/lib/sse"
import type { Kind, Stage1Data } from "@/lib/types"
import { cn } from "@/lib/utils"
import { EyeCheckGrid } from "./EyeCheckGrid"

const KINDS: Kind[] = ["cancer", "benign", "random"]
const SPLITS = ["train", "val", "test"]

export function DataTab() {
  const { data, isLoading } = useStage1Data()
  if (isLoading || !data) {
    return <div className="grid gap-4 lg:grid-cols-2"><CardSkeleton rows={5} /><CardSkeleton rows={5} /><CardSkeleton rows={4} /><CardSkeleton rows={4} /></div>
  }
  return (
    <div className="space-y-4">
      <div className="grid gap-4 lg:grid-cols-2">
        <Step1Card data={data} />
        <Step2Card data={data} />
      </div>
      <div className="grid gap-4 lg:grid-cols-2">
        <FailuresCard data={data} />
        <DensityCard data={data} />
      </div>
      <EyeCheckGrid />
    </div>
  )
}

// ---------- step 1 ----------

function Step1Card({ data }: { data: Stage1Data }) {
  const s = data.step1
  const [jobId, setJobId] = useState<string | null>(null)
  const action = <JobButton job="cohort" size="sm" variant="outline" onStarted={setJobId}>Run step 1</JobButton>
  return (
    <Section title="Step 1 · cohort" description={s ? `Last run ${s.updated ?? "—"}` : "cohort/patients.csv missing"} action={action}>
      {!s ? (
        <EmptyState message="No cohort yet: files missing. Step 1 (step1_cohort.py) writes patients.csv, scans.csv and control_nodules.csv." />
      ) : (
        <div className="space-y-4">
          <Table>
            <TableHeader>
              <TableRow><TableHead>Split</TableHead><TableHead className="text-right">Cases</TableHead><TableHead className="text-right">Controls</TableHead><TableHead className="text-right">Total</TableHead></TableRow>
            </TableHeader>
            <TableBody>
              {[...SPLITS, ...Object.keys(s.splits).filter((k) => !SPLITS.includes(k))].filter((k) => s.splits[k]).map((k) => {
                const r = s.splits[k]
                return (
                  <TableRow key={k}>
                    <TableCell>{k}</TableCell>
                    <TableCell className="tabular text-right">{num(r.cases)}</TableCell>
                    <TableCell className="tabular text-right">{num(r.controls)}</TableCell>
                    <TableCell className="tabular text-right">{num(r.cases + r.controls)}</TableCell>
                  </TableRow>
                )
              })}
              <TableRow className="font-medium">
                <TableCell>all</TableCell>
                <TableCell className="tabular text-right">{num(Object.values(s.splits).reduce((a, r) => a + r.cases, 0))}</TableCell>
                <TableCell className="tabular text-right">{num(Object.values(s.splits).reduce((a, r) => a + r.controls, 0))}</TableCell>
                <TableCell className="tabular text-right">{num(s.patients)}</TableCell>
              </TableRow>
            </TableBody>
          </Table>
          {(s.scans !== undefined || s.annotated !== undefined) && (
            <div>
              <KV k="Screenings (one series each)" v={num(s.scans)} />
              <KV k="Annotated (Sybil boxes)" v={num(s.annotated)} />
            </div>
          )}
          <CohortRules />
        </div>
      )}
      {jobId && <JobCard jobId={jobId} title="Step 1 · cohort" className="mt-4" logClassName="h-40" />}
    </Section>
  )
}

function CohortRules() {
  return (
    <details className="rounded-lg border p-3 text-xs text-muted-foreground">
      <summary className="cursor-pointer font-medium text-foreground">Cohort rules</summary>
      <ul className="mt-2 list-disc space-y-1 pl-4">
        <li><b className="text-foreground">Cases:</b> every patient with at least one Sybil box.</li>
        <li><b className="text-foreground">Controls</b> (all must hold): <code>can_scr == 0</code> and no <code>candx_days</code>; <code>canc_free_days ≥ last screening day + 365</code>; at least one <code>sct_ab_desc == 51</code> record with a valid slice number and diameter; ≥ 2 usable screenings. Sampled at 3 per case.</li>
        <li><b className="text-foreground">Series per screening:</b> drop localizers, series with &lt; 50 slices and compressed (JPEG) series; keep the thinnest (ties: more slices). Annotated screenings use the annotated series.</li>
        <li><b className="text-foreground">Split:</b> 70 / 15 / 15 by patient, stratified by label, seed 42. No patient twice, no screening with two series.</li>
      </ul>
    </details>
  )
}

// ---------- step 2 ----------

function parseTime(s: string | null | undefined): number | null {
  if (!s) return null
  const t = new Date(s.replace(" ", "T")).getTime()
  return Number.isFinite(t) ? t : null
}

function Step2Card({ data }: { data: Stage1Data }) {
  const s = data.step2
  const jobs = useJobs("extract", 5)
  const active = jobs.data?.jobs.find((j) => j.status === "running" || j.status === "queued")
  const [startedId, setStartedId] = useState<string | null>(null)
  const runningId = s?.running ?? active?.id ?? null
  const jobId = runningId ?? startedId
  const meta = jobs.data?.jobs.find((j) => j.id === jobId)
  const ev = useJobEvents(runningId)
  const stop = useStopJob()

  // speed: scans done in this job / wall time since the job started (or since this page first saw it)
  const firstSeen = useRef<{ t: number; done: number } | null>(null)
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    if (!runningId) return
    const t = window.setInterval(() => setNow(Date.now()), 5000)
    return () => window.clearInterval(t)
  }, [runningId])
  const hist = ev.history.filter((h) => h.done !== undefined)
  const last = hist.at(-1)
  const liveDone = last ? Number(last.done) : null
  if (liveDone !== null && !firstSeen.current) firstSeen.current = { t: Date.now(), done: liveDone }
  const done = liveDone ?? s?.done ?? 0
  const total = (last ? Number(last.total) : null) ?? s?.total ?? null
  let speed: number | null = null // scans per hour
  const start = parseTime(meta?.start)
  if (hist.length >= 2 && start) {
    const scans = Number(hist.at(-1)!.done) - Number(hist[0].done) + 1
    const h = (now - start) / 3.6e6
    if (h > 0.003) speed = scans / h
  } else if (firstSeen.current && liveDone !== null && now - firstSeen.current.t > 30_000) {
    speed = (liveDone - firstSeen.current.done) / ((now - firstSeen.current.t) / 3.6e6)
  }
  const eta = speed && total ? (total - done) / speed : null
  const disk = last?.gb !== undefined ? Number(last.gb) : data.disk_gb

  const action = runningId ? (
    <Button size="sm" variant="outline" onClick={() => stop.mutate(runningId)} disabled={stop.isPending}><Square /> Stop</Button>
  ) : (
    <JobButton job="extract" size="sm" variant="outline" onStarted={setStartedId}>{s && s.done > 0 ? "Resume" : "Start"}</JobButton>
  )

  return (
    <Section
      title="Step 2 · patches"
      description={runningId ? <span className="inline-flex items-center gap-2"><StatusPill status="running" /> extracting, resumable</span> : s ? `Last update ${s.updated ?? "—"}` : "patches/index.csv missing"}
      action={action}
    >
      {!s ? (
        <EmptyState message="No patches yet. Step 2 (step2_patches.py) needs the cohort from step 1; start it above." />
      ) : (
        <div className="space-y-4">
          <div className="space-y-1.5">
            <div className="flex items-baseline justify-between text-sm">
              <span className="text-muted-foreground">Scans</span>
              <span className="tabular font-medium">{num(done)} / {num(total)}{total ? <span className="text-muted-foreground"> · {pct(done / total, 1)}</span> : null}</span>
            </div>
            <Progress value={total ? (100 * done) / total : 0} className="h-2" />
          </div>
          <div className="grid grid-cols-2 gap-x-6 sm:grid-cols-2">
            <KV k="Speed" v={speed !== null ? `${num(speed)} scans/h` : runningId ? "measuring…" : "—"} />
            <KV k="ETA" v={eta !== null ? (eta < 1 ? `${Math.round(eta * 60)} min` : `${eta.toFixed(1)} h`) : "—"} />
            <KV k="Disk" v={`${disk.toFixed(1)} / ${data.max_gb} GB`} />
            <KV k="Patches · patients" v={`${num(s.patches)} · ${num(s.patients)}`} />
          </div>
          <PatchBars byKind={s.by_kind} bySplit={s.by_split} />
          {!s.files_present && <p className="text-xs text-warning">Patch files are not on disk (index only): images and the eye check are unavailable.</p>}
        </div>
      )}
      {jobId && <JobCard jobId={jobId} title="Step 2 · extract" className="mt-4" logClassName="h-40" />}
    </Section>
  )
}

/** Patches by kind as stacked horizontal bars: one per split plus the total. */
function PatchBars({ byKind, bySplit }: { byKind: Partial<Record<Kind, number>>; bySplit: Record<string, Partial<Record<Kind, number>>> }) {
  const rows = [
    ...SPLITS.filter((s) => bySplit[s]).map((s) => ({ name: s, counts: bySplit[s] })),
    { name: "all", counts: byKind },
  ]
  const max = Math.max(...rows.map((r) => KINDS.reduce((a, k) => a + (r.counts[k] ?? 0), 0)), 1)
  return (
    <div className="space-y-2">
      <div className="flex flex-wrap gap-3 text-xs text-muted-foreground">
        {KINDS.map((k) => <span key={k} className="inline-flex items-center gap-1.5"><KindDot kind={k} /> {k} {num(byKind[k] ?? 0)}</span>)}
      </div>
      {rows.map((r) => {
        const tot = KINDS.reduce((a, k) => a + (r.counts[k] ?? 0), 0)
        return (
          <div key={r.name} className="flex items-center gap-2 text-xs">
            <span className="w-10 shrink-0 text-muted-foreground">{r.name}</span>
            <div className="flex h-4 flex-1 overflow-hidden rounded-sm bg-muted">
              <div className="flex h-full" style={{ width: `${(100 * tot) / max}%` }}>
                {KINDS.map((k) => (r.counts[k] ? (
                  <div key={k} className="h-full" title={`${k}: ${num(r.counts[k])}`}
                    style={{ width: `${(100 * r.counts[k]!) / tot}%`, background: KIND[k] }} />
                ) : null))}
              </div>
            </div>
            <span className="tabular w-14 shrink-0 text-right">{num(tot)}</span>
          </div>
        )
      })}
    </div>
  )
}

// ---------- failures ----------

function FailuresCard({ data }: { data: Stage1Data }) {
  const s = data.step2
  const rows = Object.entries(s?.failures ?? {}).sort((a, b) => b[1] - a[1])
  const shown = rows.reduce((a, r) => a + r[1], 0)
  return (
    <Section title="Failures" description={s ? `${num(s.n_failures)} problems in failures.csv, grouped by reason (digits → N)` : undefined}>
      {!s ? (
        <EmptyState message="No failures.csv yet. Step 2 (extract) writes it." />
      ) : rows.length === 0 ? (
        <p className="text-sm text-muted-foreground">No failures recorded.</p>
      ) : (
        <Table>
          <TableHeader><TableRow><TableHead>Reason</TableHead><TableHead className="text-right">n</TableHead><TableHead className="text-right">share</TableHead></TableRow></TableHeader>
          <TableBody>
            {rows.map(([reason, n]) => (
              <TableRow key={reason}>
                <TableCell className="max-w-[28ch] font-mono text-xs whitespace-normal break-words sm:max-w-none">{reason}</TableCell>
                <TableCell className="tabular text-right">{num(n)}</TableCell>
                <TableCell className="tabular text-right text-muted-foreground">{pct(n / s.n_failures, 1)}</TableCell>
              </TableRow>
            ))}
            {s.n_failures > shown && (
              <TableRow><TableCell className="text-xs text-muted-foreground">other reasons</TableCell><TableCell className="tabular text-right">{num(s.n_failures - shown)}</TableCell><TableCell /></TableRow>
            )}
          </TableBody>
        </Table>
      )}
    </Section>
  )
}

// ---------- density ----------

const HU_MIN = -1000
const HU_MAX = 200
const EXPECTED: Record<Kind, { lo: number; hi: number; text: string }> = {
  cancer: { lo: -400, hi: HU_MAX, text: "solid: > −400 HU" },
  benign: { lo: -400, hi: HU_MAX, text: "solid: > −400 HU" },
  random: { lo: -950, hi: -750, text: "open lung: ≈ −850 HU" },
}
const x = (hu: number) => `${(100 * (Math.min(HU_MAX, Math.max(HU_MIN, hu)) - HU_MIN)) / (HU_MAX - HU_MIN)}%`

function DensityCard({ data }: { data: Stage1Data }) {
  const d = data.step2?.density ?? {}
  const kinds = KINDS.filter((k) => d[k])
  return (
    <Section title="Density check" description="Mean HU of the centre 4×4×4 voxels, 200 patches per kind. Shaded band = expected range; bar = median.">
      {!kinds.length ? (
        <EmptyState message="No patch files on disk. Step 2 (extract) writes them." />
      ) : (
        <div className="space-y-4">
          {kinds.map((k) => {
            const v = d[k]!
            const e = EXPECTED[k]
            const okay = v.median_hu >= e.lo && v.median_hu <= e.hi
            return (
              <div key={k} className="space-y-1">
                <div className="flex flex-wrap items-baseline justify-between gap-x-3 text-sm">
                  <span className="inline-flex items-center gap-1.5 font-medium"><KindDot kind={k} /> {k}</span>
                  <span className="tabular text-xs">
                    median <b>{num(v.median_hu)} HU</b> · solid {pct(v.solid_share)} · n {v.n} ·{" "}
                    <span className={okay ? "text-success" : "text-warning"}>{okay ? "✓" : "⚠"} expected {e.text}</span>
                  </span>
                </div>
                <div className="relative h-8 rounded-md bg-muted/60">
                  <div className="absolute inset-y-0 rounded-md" style={{ left: x(e.lo), width: `calc(${x(e.hi)} - ${x(e.lo)})`, background: `${KIND[k]}22`, border: `1px dashed ${KIND[k]}88` }} />
                  {v.values.map((hu, i) => (
                    <span key={i} className="absolute size-1 rounded-full" style={{ left: x(hu), top: `${20 + ((i * 37) % 60)}%`, background: KIND[k], opacity: 0.45 }} />
                  ))}
                  <div className="absolute inset-y-0 w-0.5 bg-foreground" style={{ left: x(v.median_hu) }} title={`median ${num(v.median_hu)} HU`} />
                </div>
              </div>
            )
          })}
          <div className="relative h-4 text-[10px] text-muted-foreground">
            {[-1000, -800, -600, -400, -200, 0, 200].map((t) => (
              <span key={t} className={cn("tabular absolute", t === HU_MIN ? "" : t === HU_MAX ? "-translate-x-full" : "-translate-x-1/2")} style={{ left: x(t) }}>{t}</span>
            ))}
          </div>
          <p className="text-xs text-muted-foreground">Cancer and benign centres should be solid tissue; random centres open lung. A low cancer median means many centres miss the lesion.</p>
        </div>
      )}
    </Section>
  )
}
