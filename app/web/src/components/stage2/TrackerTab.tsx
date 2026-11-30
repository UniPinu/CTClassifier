// Step 4c: the tracker. Settings + Overfit / Train (live log and curve), the evaluation-plan helper,
// results table, Δ chart, per-anchor-year multiples, spec @ 90% sensitivity, movers and training curve.
import { AlertTriangle, CheckCircle2, ListOrdered, Loader2 } from "lucide-react"
import { useMemo, useState } from "react"
import { useNavigate } from "react-router-dom"
import { AucText, CardSkeleton, EmptyState, Section, SplitBadge, StatusPill } from "@/components/common"
import { CurveChart } from "@/components/charts/charts"
import { JobButton } from "@/components/jobs/JobButton"
import { JobCard } from "@/components/jobs/LogView"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { Input } from "@/components/ui/input"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Switch } from "@/components/ui/switch"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { useApi, useJobs, useStartJob } from "@/lib/api"
import { ARCH, SERIES } from "@/lib/colors"
import { num, pct, signed } from "@/lib/format"
import type { CurvePoint, JobMeta, MoverPoint, Stage2Result } from "@/lib/types"
import { cn } from "@/lib/utils"
import { AnchorMultiples } from "./AnchorMultiples"
import { DeltaChart } from "./DeltaChart"
import { MoversScatter } from "./MoversScatter"
import { Choice } from "./shared"

const settingName = (k: number, early: boolean, plain: boolean) => `k${k}${early ? "_early" : ""}${plain ? "_plain" : ""}`

/** CONTEXT.md 7.5, in order (the --test runs are on the Run & Test page). */
const PLAN: { type: "overfit2" | "train2"; scans: number; early: boolean; plain: boolean; why: string }[] = [
  { type: "overfit2", scans: 2, early: false, plain: false, why: "does the code work? (train loss < 0.1)" },
  { type: "train2", scans: 2, early: false, plain: false, why: "does history help at the newest known screening?" },
  { type: "train2", scans: 3, early: false, plain: false, why: "same, with 3 screenings" },
  { type: "train2", scans: 2, early: true, plain: false, why: "does history help a year earlier?" },
  { type: "train2", scans: 1, early: false, plain: false, why: "sanity: without history ≈ Stage 1" },
  { type: "train2", scans: 3, early: false, plain: true, why: "does the explicit change input matter?" },
]

const SETTING_ORDER = (s: string) => {
  const m = s.match(/^k(\d)(_early)?(_plain)?/)
  return m ? +m[1] * 10 + (m[2] ? 1 : 0) + (m[3] ? 2 : 0) : 99
}

export function TrackerTab() {
  const res = useApi<{ rows: Stage2Result[] }>("/stage2/results", { refetchInterval: 30_000 })
  const [showAll, setShowAll] = useState(false)
  const [splitF, setSplitF] = useState<"val" | "test" | "all">("val")

  const { newest, shown } = useMemo(() => {
    const rows = [...(res.data?.rows ?? [])].sort((a, b) => a.time.localeCompare(b.time))
    const latest = new Map<string, Stage2Result>()
    for (const r of rows) latest.set(`${r.setting}|${r.split}`, r)
    const order = (a: Stage2Result, b: Stage2Result) =>
      SETTING_ORDER(a.setting) - SETTING_ORDER(b.setting) || a.setting.localeCompare(b.setting) ||
      a.split.localeCompare(b.split) || b.time.localeCompare(a.time)
    const newest = [...latest.values()].sort(order)
    const pick = (showAll ? rows : newest).filter((r) => splitF === "all" || r.split === splitF)
    return { newest, shown: [...pick].sort(order) }
  }, [res.data, showAll, splitF])
  const latestKeys = new Set(newest.map((r) => `${r.setting}|${r.split}|${r.time}`))
  const chartRows = newest.filter((r) => splitF === "all" || r.split === splitF)
  const hasTest = newest.some((r) => r.split === "test")

  return (
    <div className="space-y-4">
      <SettingsCard newest={newest} />
      {res.isLoading ? (
        <CardSkeleton rows={6} />
      ) : !newest.length ? (
        <Section title="Results">
          <EmptyState message="No tracker results yet. Run step 4c (models/stage2_results.csv)." job="train2"
            jobLabel="Train k = 3" args={{ scans: 3, early: false, plain: false }} />
        </Section>
      ) : (
        <>
          <Section
            title="Results"
            description="models/stage2_results.csv. Windows = evaluated tracks (cancers). AUCs with 95% bootstrap CI over patients; Δ = tracker − Stage 1 on the same windows."
            action={
              <div className="flex flex-wrap items-center justify-end gap-3">
                {hasTest && <Choice value={splitF} onChange={setSplitF}
                  options={[{ value: "val", label: "val" }, { value: "test", label: "test" }, { value: "all", label: "both" }]} />}
                <label className="flex items-center gap-2 text-xs text-muted-foreground">
                  <Switch size="sm" checked={showAll} onCheckedChange={setShowAll} /> all runs
                </label>
              </div>
            }
          >
            <ResultsTable rows={shown} latest={latestKeys} showTime={showAll} />
          </Section>
          <div className="grid gap-4 xl:grid-cols-2">
            <Section title="Δ AUC: tracker − Stage 1" description="Newest run per setting. Whisker = 95% CI. Solid when the CI excludes 0, hatched otherwise."
              action={<SplitBadge split={splitF === "all" ? "—" : splitF} />}>
              <DeltaChart rows={chartRows} />
            </Section>
            <Section title="Specificity at 90% sensitivity" description="Fewer false alarms at the same sensitivity is what history should buy."
              action={<SplitBadge split={splitF === "all" ? "—" : splitF} />}>
              <Spec90Table rows={chartRows} />
            </Section>
          </div>
          <Section title="AUC per anchor year" description="Does the gain hold within each anchor year? No CI per year is stored; rows show cancers / windows."
            action={<SplitBadge split={splitF === "all" ? "—" : splitF} />}>
            <AnchorMultiples rows={chartRows} />
          </Section>
        </>
      )}
      <SettingDetail newest={newest} />
    </div>
  )
}

// ---------------------------------------------------------------------------------------------------

function SettingsCard({ newest }: { newest: Stage2Result[] }) {
  const [k, setK] = useState<"1" | "2" | "3">("3")
  const [early, setEarly] = useState(false)
  const [plain, setPlain] = useState(false)
  const [epochs, setEpochs] = useState(300)
  const [started, setStarted] = useState<string | null>(null)
  const jobs = useJobs("overfit2,train2", 20)
  const list = jobs.data?.jobs ?? []
  const active = list.filter((j) => j.status === "running" || j.status === "queued")
  const running = active.find((j) => j.status === "running")
  const shownId = running?.id ?? started ?? null
  const args = { scans: +k, early, plain }
  const env = { P5_TRACKER_EPOCHS: epochs }
  const setting = settingName(+k, early, plain)
  const existing = newest.find((r) => r.setting === setting && r.split === "val")

  return (
    <Section
      title="Step 4c · train the tracker"
      description={<>The <span style={{ color: ARCH.trained.fg }}>trained</span> GRU on frozen <span style={{ color: ARCH.frozen.fg }}>Stage 1</span> embeddings. Training overwrites models/tracker_{setting}.pt and appends a row to stage2_results.csv.</>}
      action={<PlanButton epochs={epochs} />}
    >
      <div className="flex flex-wrap items-end gap-x-6 gap-y-3">
        <Choice label="k (screenings)" value={k} onChange={setK} options={[{ value: "1", label: "1" }, { value: "2", label: "2" }, { value: "3", label: "3" }]} />
        <label className="flex items-center gap-2 text-sm">
          <Switch checked={early} onCheckedChange={setEarly} /> early
          <span className="text-xs text-muted-foreground">(end one screening before the anchor)</span>
        </label>
        <label className="flex items-center gap-2 text-sm">
          <Switch checked={plain} onCheckedChange={setPlain} /> plain
          <span className="text-xs text-muted-foreground">(no change input)</span>
        </label>
        <label className="flex items-center gap-2 text-sm">
          epochs
          <Input type="number" min={1} max={5000} value={epochs} className="h-8 w-20"
            onChange={(e) => setEpochs(Math.max(1, Math.min(5000, Math.round(+e.target.value) || 1)))} />
        </label>
      </div>
      <div className="mt-4 flex flex-wrap items-center gap-2">
        <span className="font-mono text-xs">{setting}</span>
        <JobButton job="overfit2" args={args} env={env} size="sm" variant="outline" onStarted={setStarted}>Overfit check</JobButton>
        <JobButton job="train2" args={args} env={env} size="sm" onStarted={setStarted}>Train</JobButton>
        {existing && <span className="text-xs text-muted-foreground">last run {existing.time}: Δ {signed(existing.auc_diff)}</span>}
      </div>
      {active.length > 0 && (
        <div className="mt-3 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted-foreground">
          {active.map((j) => (
            <span key={j.id} className="inline-flex items-center gap-1.5">
              <StatusPill status={j.status} /> {j.type} {settingName(Number(j.args.scans ?? 2), !!j.args.early, !!j.args.plain)}
            </span>
          ))}
        </div>
      )}
      {shownId && (
        <div className="mt-4 grid gap-4 lg:grid-cols-2">
          <JobCard jobId={shownId} title={jobTitle(list.find((j) => j.id === shownId))} logClassName="h-56" />
          <LiveCurve jobId={shownId} />
        </div>
      )}
    </Section>
  )
}

const jobTitle = (j?: JobMeta) =>
  j ? `${j.type} · ${settingName(Number(j.args.scans ?? 2), !!j.args.early, !!j.args.plain)}` : "tracker job"

function LiveCurve({ jobId }: { jobId: string }) {
  const q = useApi<JobMeta>(`/jobs/${jobId}`, {
    refetchInterval: (qq) => (qq.state.data && !["running", "queued"].includes(qq.state.data.status) ? false : 3000),
  })
  const meta = q.data
  const curve = (meta?.curve ?? []) as CurvePoint[]
  const overfit = meta?.type === "overfit2"
  const verdict = meta?.metrics?.verdict as string | undefined
  const finalLoss = meta?.metrics?.final_loss as number | undefined
  const total = Number(meta?.env?.P5_TRACKER_EPOCHS ?? 300)
  const last = curve[curve.length - 1]
  return (
    <div className="min-w-0 space-y-2 rounded-lg border p-3">
      <div className="flex flex-wrap items-center justify-between gap-2 text-sm">
        <span className="font-medium">{overfit ? "Train loss" : "Validation AUC"} (live)</span>
        <span className="tabular text-xs text-muted-foreground">
          {last ? `epoch ${last.epoch} / ${total}` : meta?.status === "queued" ? "queued" : "waiting for the first epoch"}
        </span>
      </div>
      {curve.length === 0 ? (
        <div className="flex h-[200px] items-center justify-center text-xs text-muted-foreground">
          {q.isLoading || meta?.status === "running" ? <Loader2 className="size-4 animate-spin" /> : "No epochs logged."}
        </div>
      ) : overfit ? (
        <CurveChart data={curve as unknown as Record<string, number>[]} height={200}
          series={[{ key: "train_loss", name: "train loss", color: SERIES.tracker }]} refLine={{ y: 0.1, label: "0.1" }} />
      ) : (
        <CurveChart data={curve as unknown as Record<string, number>[]} height={200}
          series={[{ key: "val_auc", name: "val AUC", color: SERIES.tracker }]} />
      )}
      {verdict && (
        <p className={cn("flex items-center gap-1.5 text-sm", verdict === "OK" ? "text-success" : "text-destructive")}>
          {verdict === "OK" ? <CheckCircle2 className="size-4" /> : <AlertTriangle className="size-4" />}
          Overfit check {verdict}{finalLoss !== undefined && ` · final train loss ${finalLoss.toFixed(4)}`}
        </p>
      )}
      {!overfit && meta?.metrics?.tracker_auc !== undefined && (
        <p className="text-xs text-muted-foreground">
          Result: tracker {Number(meta.metrics.tracker_auc).toFixed(3)} · Stage 1 {Number(meta.metrics.stage1_auc ?? NaN).toFixed(3)}
          {meta.metrics.diff !== undefined && <> · Δ {signed(Number(meta.metrics.diff))} [{signed(Number(meta.metrics.diff_lo))}, {signed(Number(meta.metrics.diff_hi))}]</>}
        </p>
      )}
    </div>
  )
}

/** Queues the six runs of the evaluation plan (CONTEXT.md 7.5) behind each other in the compute lane. */
function PlanButton({ epochs }: { epochs: number }) {
  const [open, setOpen] = useState(false)
  const [state, setState] = useState<{ i: number; done: boolean; error?: string } | null>(null)
  const start = useStartJob()
  const run = async () => {
    setState({ i: 0, done: false })
    for (let i = 0; i < PLAN.length; i++) {
      const p = PLAN[i]
      setState({ i, done: false })
      try {
        await start.mutateAsync({
          type: p.type, args: { scans: p.scans, early: p.early, plain: p.plain }, env: { P5_TRACKER_EPOCHS: epochs }, queue: true,
        })
      } catch (e) {
        setState({ i, done: true, error: (e as Error).message })
        return
      }
      // job ids are "<yyyymmdd-hhmmss>-<type>": keep same-type submissions in different seconds
      if (i < PLAN.length - 1) await new Promise((r) => setTimeout(r, 1100))
    }
    setState({ i: PLAN.length, done: true })
  }
  const busy = state !== null && !state.done
  return (
    <>
      <Button size="sm" variant="outline" onClick={() => { setState(null); setOpen(true) }}><ListOrdered /> Run the evaluation plan</Button>
      <Dialog open={open} onOpenChange={(o) => !busy && setOpen(o)}>
        <DialogContent className="sm:max-w-lg">
          <DialogHeader>
            <DialogTitle>Run the evaluation plan</DialogTitle>
            <DialogDescription>
              Queues these runs in the compute lane, one after the other, with {epochs} tracker epochs. Each overwrites its
              models/tracker_*.pt and appends a row to stage2_results.csv. The --test runs are on the Run &amp; Test page.
            </DialogDescription>
          </DialogHeader>
          <ol className="space-y-1.5 text-sm">
            {PLAN.map((p, i) => (
              <li key={i} className="flex items-start gap-2">
                <span className="mt-0.5 w-4 shrink-0 text-right text-xs text-muted-foreground">
                  {state && (i < state.i || (state.done && !state.error)) ? <CheckCircle2 className="size-3.5 text-success" />
                    : state && i === state.i && !state.done ? <Loader2 className="size-3.5 animate-spin" /> : i + 1}
                </span>
                <span>
                  <span className="font-mono text-xs">{p.type} --scans {p.scans}{p.early ? " --early" : ""}{p.plain ? " --plain" : ""}</span>
                  <span className="block text-xs text-muted-foreground">{p.why}</span>
                </span>
              </li>
            ))}
          </ol>
          {state?.error && <p className="text-sm text-destructive">Stopped at run {state.i + 1}: {state.error}</p>}
          {state?.done && !state.error && <p className="text-sm text-success">All {PLAN.length} runs queued. Follow them in the job dock.</p>}
          <DialogFooter>
            <Button variant="outline" onClick={() => setOpen(false)} disabled={busy}>{state?.done ? "Close" : "Cancel"}</Button>
            {!state?.done && <Button onClick={run} disabled={busy}>{busy ? <Loader2 className="animate-spin" /> : <ListOrdered />} Queue {PLAN.length} runs</Button>}
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </>
  )
}

// ---------------------------------------------------------------------------------------------------

function ResultsTable({ rows, latest, showTime }: { rows: Stage2Result[]; latest: Set<string>; showTime: boolean }) {
  return (
    <div className="overflow-x-auto">
      <Table>
        <TableHeader>
          <TableRow>
            <TableHead>Setting</TableHead>
            <TableHead>Split</TableHead>
            <TableHead className="text-right">Windows (cancers)</TableHead>
            <TableHead>AUC Stage 1</TableHead>
            <TableHead>AUC trend</TableHead>
            <TableHead>AUC tracker</TableHead>
            <TableHead>Δ tracker − Stage 1</TableHead>
            <TableHead className="text-right">best epoch</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {rows.map((r) => {
            const isLatest = latest.has(`${r.setting}|${r.split}|${r.time}`)
            const excl = r.auc_diff_lo > 0 || r.auc_diff_hi < 0
            return (
              <TableRow key={`${r.setting}|${r.split}|${r.time}`} className={cn(showTime && !isLatest && "text-muted-foreground")}>
                <TableCell>
                  <div className="font-mono text-xs font-medium">{r.setting}</div>
                  <div className="text-[11px] text-muted-foreground">{r.time}{showTime && isLatest && " · newest"}</div>
                </TableCell>
                <TableCell><SplitBadge split={r.split} /></TableCell>
                <TableCell className="tabular text-right">{num(r.n_eval)} ({num(r.n_eval_cancer)})</TableCell>
                <TableCell><AucText v={{ auc: r.auc_stage1, lo: r.auc_stage1_lo, hi: r.auc_stage1_hi }} /></TableCell>
                <TableCell><AucText v={{ auc: r.auc_trend, lo: r.auc_trend_lo, hi: r.auc_trend_hi }} /></TableCell>
                <TableCell><AucText v={{ auc: r.auc_tracker, lo: r.auc_tracker_lo, hi: r.auc_tracker_hi }} /></TableCell>
                <TableCell>
                  <span className="tabular inline-flex flex-wrap items-baseline gap-x-1.5">
                    <span className={cn("font-medium", excl && (r.auc_diff > 0 ? "text-success" : "text-destructive"))}>{signed(r.auc_diff)}</span>
                    <span className="text-xs text-muted-foreground">[{signed(r.auc_diff_lo)}, {signed(r.auc_diff_hi)}]</span>
                  </span>
                </TableCell>
                <TableCell className="tabular text-right">{r.best_epoch}</TableCell>
              </TableRow>
            )
          })}
        </TableBody>
      </Table>
    </div>
  )
}

function Spec90Table({ rows }: { rows: Stage2Result[] }) {
  if (!rows.length) return <p className="text-sm text-muted-foreground">No rows for this split.</p>
  const cols = [
    { key: "spec90_stage1" as const, name: "Stage 1", color: SERIES.stage1 },
    { key: "spec90_trend" as const, name: "trend", color: SERIES.trend },
    { key: "spec90_tracker" as const, name: "tracker", color: SERIES.tracker },
  ]
  return (
    <div className="overflow-x-auto">
      <Table>
        <TableHeader>
          <TableRow>
            <TableHead>Setting</TableHead>
            {cols.map((c) => (
              <TableHead key={c.key} className="text-right">
                <span className="inline-flex items-center gap-1.5"><span className="size-2 rounded-full" style={{ background: c.color }} />{c.name}</span>
              </TableHead>
            ))}
          </TableRow>
        </TableHeader>
        <TableBody>
          {rows.map((r) => {
            const best = Math.max(...cols.map((c) => r[c.key]))
            return (
              <TableRow key={`${r.setting}|${r.split}`}>
                <TableCell className="font-mono text-xs">{r.setting} <SplitBadge split={r.split} className="ml-1" /></TableCell>
                {cols.map((c) => (
                  <TableCell key={c.key} className="text-right">
                    <div className="flex items-center justify-end gap-2">
                      <div className="hidden h-1.5 w-16 overflow-hidden rounded bg-muted sm:block">
                        <div className="h-full" style={{ width: `${r[c.key] * 100}%`, background: c.color }} />
                      </div>
                      <span className={cn("tabular w-12", r[c.key] === best && "font-semibold")}>{pct(r[c.key], 1)}</span>
                    </div>
                  </TableCell>
                ))}
              </TableRow>
            )
          })}
        </TableBody>
      </Table>
      <p className="mt-2 text-xs text-muted-foreground">Bold = best of the three. No CI is stored for specificity.</p>
    </div>
  )
}

// ---------------------------------------------------------------------------------------------------

function SettingDetail({ newest }: { newest: Stage2Result[] }) {
  const navigate = useNavigate()
  const [setting, setSetting] = useState<string | null>(null)
  const settings = Array.from(new Set(newest.map((r) => r.setting))).sort((a, b) => SETTING_ORDER(a) - SETTING_ORDER(b))
  const sel = setting ?? (settings.includes("k3") ? "k3" : settings[0] ?? "k3")
  const mv = useApi<{ setting: string; points: MoverPoint[]; available: string[] }>(`/stage2/movers?setting=${sel}`)
  const cv = useApi<{ setting: string; curve: CurvePoint[] }>(`/stage2/curve?setting=${sel}`)
  const options = Array.from(new Set([...settings, ...(mv.data?.available ?? [])])).sort((a, b) => SETTING_ORDER(a) - SETTING_ORDER(b))
  const row = newest.find((r) => r.setting === sel && r.split === "val")
  const curve = cv.data?.curve ?? []
  if (!options.length && !mv.isLoading) return null
  return (
    <Section
      title={<span className="flex flex-wrap items-center gap-2">Setting detail <SplitBadge split="val" /></span>}
      description="Validation windows of one setting: who moves when history is added, and how training went."
      action={
        <Select value={sel} onValueChange={setSetting}>
          <SelectTrigger size="sm" className="w-36 font-mono text-xs"><SelectValue /></SelectTrigger>
          <SelectContent>
            {options.map((s) => <SelectItem key={s} value={s} className="font-mono text-xs">{s}</SelectItem>)}
          </SelectContent>
        </Select>
      }
    >
      <div className="grid gap-6 xl:grid-cols-2">
        <div className="min-w-0 space-y-2">
          <div className="text-sm font-medium">Movers: Stage 1 score vs tracker score</div>
          {mv.isLoading ? (
            <div className="h-[340px] animate-pulse rounded-md bg-muted" />
          ) : !mv.data?.points.length ? (
            <EmptyState message={`No validation predictions for ${sel} (models/stage2_pred_${sel}_val.csv). Train it in step 4c.`} />
          ) : (
            <MoversScatter points={mv.data.points} onOpen={(pid) => navigate(`/patients/${pid}`)} />
          )}
        </div>
        <div className="min-w-0 space-y-2">
          <div className="text-sm font-medium">Training curve</div>
          {cv.isLoading ? (
            <div className="h-[340px] animate-pulse rounded-md bg-muted" />
          ) : !curve.length ? (
            <EmptyState message={`No training log for ${sel} (models/tracker_${sel}_log.csv). Train it in step 4c.`} />
          ) : (
            <>
              <CurveChart data={curve as unknown as Record<string, number>[]} height={200} yLabel="val AUC"
                series={[{ key: "val_auc", name: "tracker val AUC", color: SERIES.tracker }]}
                refLine={row ? { y: row.auc_stage1, label: `Stage 1 ${row.auc_stage1.toFixed(3)}` } : undefined} />
              <CurveChart data={curve as unknown as Record<string, number>[]} height={130} yLabel="loss"
                series={[{ key: "train_loss", name: "train loss", color: SERIES.trend }]} />
              {row && (
                <p className="text-xs text-muted-foreground">
                  Best epoch {row.best_epoch} (val AUC {row.best_val_auc.toFixed(3)}); trained on {num(row.n_train)} windows ({num(row.n_train_cancer)} cancers).
                </p>
              )}
            </>
          )}
        </div>
      </div>
    </Section>
  )
}

