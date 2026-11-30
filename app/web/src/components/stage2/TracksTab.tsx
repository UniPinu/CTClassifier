// Step 4a: build tracks. Progress + Start / Stop, alignment accuracy vs radiologist boxes,
// match scores, known vs aligned, tracks by length, same-crop check, and the track viewer.
import { AlertTriangle, ChevronLeft, ChevronRight, Square } from "lucide-react"
import { useState } from "react"
import { Link, useNavigate } from "react-router-dom"
import { CardSkeleton, EmptyState, KV, LabelBadge, MetricCard, Section, SplitBadge } from "@/components/common"
import { TrackStrip } from "@/components/images/PatchTile"
import { JobButton } from "@/components/jobs/JobButton"
import { JobCard } from "@/components/jobs/LogView"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Progress } from "@/components/ui/progress"
import { Skeleton } from "@/components/ui/skeleton"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { img, useApi, useStopJob } from "@/lib/api"
import { CONTROL, KIND } from "@/lib/colors"
import { num, pct } from "@/lib/format"
import { useJobEvents } from "@/lib/sse"
import type { AlignStats, TrackPage, TracksSummary } from "@/lib/types"
import { BinHist, Choice, Legend, StackBar } from "./shared"

export function TracksTab() {
  const q = useApi<TracksSummary>("/stage2/tracks/summary", {
    refetchInterval: (qq) => (qq.state.data?.running ? 5000 : 30_000),
  })
  const d = q.data
  return (
    <div className="space-y-4">
      {q.isLoading || !d ? <CardSkeleton rows={3} /> : <ProgressCard d={d} />}
      {q.isLoading ? (
        <div className="grid gap-4 lg:grid-cols-2"><CardSkeleton rows={6} /><CardSkeleton rows={6} /></div>
      ) : !d?.exists || !d.summary ? (
        <Section title="Track checks">
          <EmptyState message="No tracks yet. Run step 4a (tracks/tracks.csv)." job="tracks" jobLabel="Start step 4a" args={{ workers: 6 }} />
        </Section>
      ) : (
        <>
          <AlignmentCard s={d.summary} />
          <div className="grid gap-4 lg:grid-cols-2">
            <MatchCard s={d.summary} />
            <SourceCard s={d.summary} check={d.check} />
          </div>
          {(d.grids.cancer || d.grids.benign) && <GridsCard grids={d.grids} v={d.check_updated} />}
          <TrackViewer />
        </>
      )}
    </div>
  )
}

function ProgressCard({ d }: { d: TracksSummary }) {
  const [workers, setWorkers] = useState(6)
  const [started, setStarted] = useState<string | null>(null)
  const [checkJob, setCheckJob] = useState<string | null>(null)
  const stop = useStopJob()
  const live = useJobEvents(d.running)
  const p = live.progress
  const done = d.running && p.done !== undefined ? Number(p.done) : d.done
  const total = d.running && p.total !== undefined ? Number(p.total) : d.total
  const frac = total ? done / total : null
  const jobId = d.running ?? started
  const finished = total !== null && done >= total && total > 0
  return (
    <Section
      title="Step 4a · build tracks"
      description="Per patient: load every screening up to the anchor, walk each known lesion back one screening at a time (template matching), crop 72³ cubes. Resumable."
      action={
        <div className="flex flex-wrap items-center gap-2">
          {d.running ? (
            <Button size="sm" variant="outline" onClick={() => stop.mutate(d.running!)} disabled={stop.isPending}>
              <Square /> Stop
            </Button>
          ) : (
            <>
              <label className="flex items-center gap-1 text-xs text-muted-foreground">
                workers
                <Input type="number" min={1} max={12} value={workers} onChange={(e) => setWorkers(Math.max(1, Math.min(12, +e.target.value || 1)))}
                  className="h-7 w-14 text-xs" />
              </label>
              <JobButton job="tracks" args={{ workers }} size="sm" onStarted={setStarted}>
                {d.done > 0 && !finished ? "Resume" : "Start"}
              </JobButton>
            </>
          )}
          <JobButton job="check4" size="sm" variant="outline" onStarted={setCheckJob}>Run check4</JobButton>
        </div>
      }
    >
      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
        <MetricCard title="Patients done">
          {num(done)} <span className="text-sm font-normal text-muted-foreground">/ {num(total)}</span>
        </MetricCard>
        <MetricCard title="Tracks">
          {num(d.running && p.tracks !== undefined ? Number(p.tracks) : d.summary?.tracks)}
          {d.running && <span className="ml-1 text-xs font-normal text-muted-foreground">last patient</span>}
        </MetricCard>
        <MetricCard title="Cubes">
          {num(d.running && p.cubes !== undefined ? Number(p.cubes) : d.summary?.cubes)}
          {d.running && <span className="ml-1 text-xs font-normal text-muted-foreground">last patient</span>}
        </MetricCard>
        <MetricCard title="Disk">
          {num(d.disk_gb, 1)} <span className="text-sm font-normal text-muted-foreground">/ {d.max_gb} GB</span>
        </MetricCard>
      </div>
      {frac !== null && (
        <div className="mt-3 flex items-center gap-2 text-xs text-muted-foreground">
          <Progress value={frac * 100} className="h-1.5" />
          <span className="tabular shrink-0">{pct(frac)}</span>
        </div>
      )}
      {d.disk_gb / d.max_gb > 0.9 && (
        <p className="mt-2 flex items-center gap-1.5 text-xs text-warning"><AlertTriangle className="size-3.5" /> Disk nearly full.</p>
      )}
      {(jobId || checkJob) && (
        <div className="mt-3 grid gap-3 lg:grid-cols-2">
          {jobId && <JobCard jobId={jobId} title="tracks (step 4a)" logClassName="h-40" />}
          {checkJob && <JobCard jobId={checkJob} title="check4" logClassName="h-40" />}
        </div>
      )}
    </Section>
  )
}

function AlignRow({ name, a }: { name: string; a?: AlignStats }) {
  return (
    <TableRow>
      <TableCell>{name}</TableCell>
      <TableCell className="tabular text-right">{num(a?.n)}</TableCell>
      <TableCell className="tabular text-right">{a?.median_mm !== undefined ? `${a.median_mm.toFixed(1)} mm` : "—"}</TableCell>
      <TableCell className="tabular text-right">{pct(a?.within_10)}</TableCell>
      <TableCell className="tabular text-right">{pct(a?.within_15)}</TableCell>
    </TableRow>
  )
}

function AlignmentCard({ s }: { s: NonNullable<TracksSummary["summary"]> }) {
  const h = s.nearest_hist
  const al = s.alignment
  return (
    <Section
      title="Alignment vs radiologist boxes"
      description="Earlier cancer screenings that have their own radiologist box: distance from the matched point (before snapping) to the box. The headline accuracy of Stage 2."
    >
      <div className="grid gap-4 lg:grid-cols-[220px_1fr]">
        <div className="space-y-3">
          <MetricCard title="Median error">{h.median !== null ? `${h.median.toFixed(1)} mm` : "—"}</MetricCard>
          <div className="grid grid-cols-2 gap-3">
            <MetricCard title="≤ 10 mm">{pct(h.within_10)}</MetricCard>
            <MetricCard title="≤ 15 mm">{pct(h.within_15)}</MetricCard>
          </div>
          <p className="text-xs text-muted-foreground">n = {num(h.n)} earlier cancer cubes with a box.</p>
        </div>
        <div className="min-w-0">
          {h.n > 0 ? (
            <BinHist bins={h.bins} counts={h.counts} color={KIND.cancer} unit=" mm" lastOpen height={220}
              xLabel="alignment error (mm, last bin ≥ 47.5)"
              refLines={[
                ...(h.median !== null ? [{ x: h.median, label: `median ${h.median.toFixed(1)}` }] : []),
                { x: 10, label: "10 mm", dashed: true },
                { x: 15, label: "15 mm", dashed: true },
              ]} />
          ) : (
            <EmptyState message="No earlier cancer cubes with a box yet. Run step 4a." job="tracks" />
          )}
        </div>
      </div>
      <div className="mt-4 overflow-x-auto">
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>Compared with</TableHead>
              <TableHead className="text-right">n</TableHead>
              <TableHead className="text-right">median</TableHead>
              <TableHead className="text-right">≤ 10 mm</TableHead>
              <TableHead className="text-right">≤ 15 mm</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            <AlignRow name="cancer · box, all" a={al.cancer?.all} />
            <AlignRow name="cancer · box, 1 year back" a={al.cancer?.["1y"]} />
            <AlignRow name="cancer · box, 2 years back" a={al.cancer?.["2y"]} />
            <AlignRow name="benign · blob finder, all" a={al.benign?.all} />
          </TableBody>
        </Table>
        <p className="mt-2 text-xs text-muted-foreground">
          The benign row compares with step 2's blob finder, which picks different blobs in different years. A large
          benign error is label noise in the benign set, not misalignment (the boxes above measure alignment).
        </p>
      </div>
    </Section>
  )
}

function MatchCard({ s }: { s: NonNullable<TracksSummary["summary"]> }) {
  const m = s.match
  if (!m) return <Section title="Match scores"><EmptyState message="No matched cubes yet. Run step 4a." job="tracks" /></Section>
  const bins = Array.from({ length: m.hist.length + 1 }, (_, i) => +(i / m.hist.length).toFixed(3))
  const med = m.quantiles["0.5"]
  return (
    <Section title="Match scores"
      description="Normalised cross-correlation of the best template match, per earlier cube. Low scores are worth a look in the viewer.">
      <BinHist bins={bins} counts={m.hist} color={CONTROL} height={190} xLabel="match score (NCC)" digits={2}
        refLines={med !== undefined ? [{ x: med, label: `median ${med.toFixed(2)}` }] : []} />
      <div className="mt-3 grid gap-x-6 sm:grid-cols-2">
        <KV k="10% / 25% quantile" v={`${m.quantiles["0.1"]?.toFixed(2) ?? "—"} / ${m.quantiles["0.25"]?.toFixed(2) ?? "—"}`} />
        <KV k="75% / 90% quantile" v={`${m.quantiles["0.75"]?.toFixed(2) ?? "—"} / ${m.quantiles["0.9"]?.toFixed(2) ?? "—"}`} />
        <KV k={<span title="best match at the border of the ±20 mm search">Edge rate</span>}
          v={<span className={m.edge_rate > 0.1 ? "text-warning" : undefined}>{pct(m.edge_rate, 1)}</span>} />
      </div>
    </Section>
  )
}

function SourceCard({ s, check }: { s: NonNullable<TracksSummary["summary"]>; check: TracksSummary["check"] }) {
  const lens = Array.from(new Set([...Object.keys(s.by_length["0"] ?? {}), ...Object.keys(s.by_length["1"] ?? {})])).sort()
  const sameCrop = (check?.same_crop as [number, number] | undefined) ?? null
  const rows = [
    { key: "1" as const, name: "cancer", color: KIND.cancer },
    { key: "0" as const, name: "benign", color: CONTROL },
  ]
  return (
    <Section title="Sources and track lengths" description="known = snapped to a known lesion of that year; aligned = position from matching only.">
      <div className="space-y-3">
        {rows.map((r) => {
          const src = s.source[r.key] ?? {}
          return (
            <div key={r.key} className="space-y-1">
              <div className="flex justify-between text-xs">
                <LabelBadge cancer={r.key === "1"} role={r.key === "1" ? undefined : "control"} />
                <span className="tabular text-muted-foreground">known {num(src.known ?? 0)} · aligned {num(src.aligned ?? 0)}</span>
              </div>
              <StackBar segments={[
                { name: "known", value: src.known ?? 0, color: r.color },
                { name: "aligned", value: src.aligned ?? 0, color: r.color, opacity: 0.45 },
              ]} />
            </div>
          )
        })}
        <Legend items={[{ name: "known (solid)", color: "var(--foreground)" }, { name: "aligned (light)", color: "var(--foreground)", opacity: 0.45 }]} />
      </div>
      <div className="mt-4 overflow-x-auto">
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>Tracks by screenings</TableHead>
              {lens.map((l) => <TableHead key={l} className="text-right">{l}</TableHead>)}
              <TableHead className="text-right">total</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {rows.map((r) => {
              const by = s.by_length[r.key] ?? {}
              const tot = Object.values(by).reduce((a, b) => a + b, 0)
              return (
                <TableRow key={r.key}>
                  <TableCell><LabelBadge cancer={r.key === "1"} role="control" /></TableCell>
                  {lens.map((l) => <TableCell key={l} className="tabular text-right">{num(by[l] ?? 0)}</TableCell>)}
                  <TableCell className="tabular text-right font-medium">{num(tot)}</TableCell>
                </TableRow>
              )
            })}
          </TableBody>
        </Table>
      </div>
      <div className="mt-3">
        {sameCrop ? (
          <KV k="Anchor cubes identical to step 2"
            v={<span className={sameCrop[0] < sameCrop[1] ? "text-warning" : "text-success"}>
              {num(sameCrop[0])} / {num(sameCrop[1])}
              {sameCrop[0] < sameCrop[1] && " · see checks/stage2_crop_differs.csv"}
            </span>} />
        ) : (
          <EmptyState message="Same-crop check not run yet. Run check4 (checks/stage2_check.json)." job="check4" />
        )}
      </div>
    </Section>
  )
}

function GridsCard({ grids, v }: { grids: TracksSummary["grids"]; v?: number | null }) {
  return (
    <Section title="Track grids" description="From check4: T0 | T1 | T2 per row, for checking by eye.">
      <div className="grid gap-4 md:grid-cols-2">
        {(["cancer", "benign"] as const).filter((k) => grids[k]).map((k) => (
          <figure key={k} className="space-y-1">
            <a href={img.check(`tracks_${k}.png`, v ?? undefined)} target="_blank" rel="noreferrer">
              <img src={img.check(`tracks_${k}.png`, v ?? undefined)} alt={`${k} tracks`} className="w-full rounded-md bg-black" loading="lazy" />
            </a>
            <figcaption className="text-xs text-muted-foreground">{k}</figcaption>
          </figure>
        ))}
      </div>
    </Section>
  )
}

type LabelF = "all" | "1" | "0"
type SourceF = "all" | "known" | "aligned"
type MatchF = "off" | "0.5" | "0.7"
const PER_PAGE = 12

function TrackViewer() {
  const navigate = useNavigate()
  const [label, setLabel] = useState<LabelF>("all")
  const [source, setSource] = useState<SourceF>("all")
  const [low, setLow] = useState<MatchF>("off")
  const [page, setPage] = useState(0)
  const qs = new URLSearchParams({ page: String(page), per_page: String(PER_PAGE) })
  if (label !== "all") qs.set("label", label)
  if (source !== "all") qs.set("source", source)
  if (low !== "off") qs.set("low_match", low)
  const q = useApi<TrackPage>(`/stage2/tracks?${qs}`, { placeholderData: (prev) => prev })
  const total = q.data?.total ?? 0
  const pages = Math.max(1, Math.ceil(total / PER_PAGE))
  const reset = <T,>(f: (v: T) => void) => (v: T) => { f(v); setPage(0) }
  return (
    <Section title="Track viewer" description="Oldest left. Caption: source · match score. Click a track to open the patient.">
      <div className="mb-4 flex flex-wrap gap-x-5 gap-y-2">
        <Choice label="label" value={label} onChange={reset(setLabel)}
          options={[{ value: "all", label: "all" }, { value: "1", label: "cancer" }, { value: "0", label: "benign" }]} />
        <Choice label="source" value={source} onChange={reset(setSource)}
          options={[{ value: "all", label: "all" }, { value: "aligned", label: "has aligned" }, { value: "known", label: "known only" }]} />
        <Choice label="low match" value={low} onChange={reset(setLow)}
          options={[{ value: "off", label: "any" }, { value: "0.5", label: "< 0.5" }, { value: "0.7", label: "< 0.7" }]} />
      </div>
      {q.isLoading ? (
        <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
          {Array.from({ length: 6 }, (_, i) => <Skeleton key={i} className="h-36 w-full" />)}
        </div>
      ) : total === 0 ? (
        <p className="text-sm text-muted-foreground">No tracks match these filters.</p>
      ) : (
        <div className={q.isFetching ? "opacity-60 transition-opacity" : undefined}>
          <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
            {q.data!.tracks.map((t) => {
              const first = Math.min(...t.cubes.map((c) => c.study_yr), t.anchor_yr)
              const years = Array.from({ length: t.anchor_yr - first + 1 }, (_, i) => first + i)
              return (
                <div key={t.track_id} className="min-w-0 space-y-2 rounded-lg border p-3">
                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                    <Link to={`/patients/${t.pid}`} className="font-mono font-medium hover:underline">{t.track_id}</Link>
                    <span className="flex items-center gap-2">
                      <LabelBadge cancer={t.label} role="control" />
                      <SplitBadge split={t.split} />
                      <span className="text-muted-foreground">anchor T{t.anchor_yr}</span>
                    </span>
                  </div>
                  <div className="overflow-x-auto">
                    <TrackStrip cubes={t.cubes} years={years.length ? years : [0, 1, 2]} size={84}
                      onClick={() => navigate(`/patients/${t.pid}`)} />
                  </div>
                </div>
              )
            })}
          </div>
          <div className="mt-4 flex items-center justify-between gap-2 text-xs text-muted-foreground">
            <span className="tabular">{num(total)} tracks · page {page + 1} / {pages}</span>
            <div className="flex gap-2">
              <Button size="sm" variant="outline" disabled={page === 0} onClick={() => setPage(page - 1)}><ChevronLeft /> Prev</Button>
              <Button size="sm" variant="outline" disabled={page + 1 >= pages} onClick={() => setPage(page + 1)}>Next <ChevronRight /></Button>
            </div>
          </div>
        </div>
      )}
    </Section>
  )
}
