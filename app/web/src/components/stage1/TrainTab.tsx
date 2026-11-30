import { FlaskConical } from "lucide-react"
import { useState } from "react"
import { CardSkeleton, Section, SplitBadge, StatusPill } from "@/components/common"
import { CurveChart, type Series } from "@/components/charts/charts"
import { JobButton } from "@/components/jobs/JobButton"
import { JobCard } from "@/components/jobs/LogView"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import { Skeleton } from "@/components/ui/skeleton"
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"
import { useJobs, useStage1Run } from "@/lib/api"
import { SERIES } from "@/lib/colors"
import { auc, num } from "@/lib/format"
import { useJobEvents } from "@/lib/sse"
import type { CurvePoint, JobMeta, Stage1Run } from "@/lib/types"
import { GradcamGrid } from "./GradcamGallery"
import { FreezeButton, RunHistoryTable } from "./RunHistoryTable"
import { JobEmptyState, lossBaseline, mean, previousRun, runLabel, Stat } from "./shared"

const DEFAULTS = { epochs: "40", lr: "0.001", batch: "32", seed: "42" }

export function TrainTab({ runs, loading, selected, onSelect }: { runs: Stage1Run[]; loading: boolean; selected: string; onSelect: (id: string) => void }) {
  const [form, setForm] = useState(DEFAULTS)
  const [startedId, setStartedId] = useState<string | null>(null)
  const [view, setView] = useState<"live" | "selected">("live")
  const jobs = useJobs("train1,overfit1", 20)
  const list = jobs.data?.jobs ?? []
  const running = list.find((j) => j.status === "running") ?? list.find((j) => j.status === "queued")
  const activeId = running?.id ?? startedId
  const active = list.find((j) => j.id === activeId) ?? null
  const activeType = active?.type ?? (activeId?.endsWith("-overfit1") ? "overfit1" : activeId ? "train1" : null)
  const lastOverfit = list.find((j) => j.type === "overfit1" && j.status !== "running" && j.status !== "queued")

  const env = {
    P5_EPOCHS: Number(form.epochs), P5_LEARNING_RATE: Number(form.lr), P5_BATCH_SIZE: Number(form.batch), P5_SEED: Number(form.seed),
  }
  const valid = Number.isInteger(env.P5_EPOCHS) && env.P5_EPOCHS > 0 && env.P5_LEARNING_RATE > 0 && Number.isInteger(env.P5_BATCH_SIZE)
    && env.P5_BATCH_SIZE > 0 && Number.isInteger(env.P5_SEED)
  const started = (id: string) => { setStartedId(id); setView("live") }
  const live = activeId !== null && view === "live"
  const selRun = runs.find((r) => r.id === selected)

  return (
    <div className="space-y-4">
      <Section title="Settings" description="Sent to step3_train.py as P5_* environment overrides. Training overwrites models/best.pt; the app copies it into runs/{id}/ afterwards.">
        <div className="flex flex-wrap items-end gap-3">
          {([["epochs", "Epochs", "1"], ["lr", "Learning rate", "0.0001"], ["batch", "Batch size", "1"], ["seed", "Seed", "1"]] as const).map(([k, label, step]) => (
            <div key={k} className="w-[calc(50%-0.375rem)] space-y-1 sm:w-28">
              <Label htmlFor={`s1-${k}`} className="text-xs">{label}</Label>
              <Input id={`s1-${k}`} type="number" inputMode="decimal" step={step} min={0} value={form[k]} className="tabular"
                onChange={(e) => setForm((f) => ({ ...f, [k]: e.target.value }))} />
            </div>
          ))}
          <div className="flex flex-wrap gap-2">
            <JobButton job="overfit1" env={env} variant="outline" disabled={!valid} onStarted={started} icon={false}>
              <FlaskConical /> Overfit check
            </JobButton>
            <JobButton job="train1" env={env} disabled={!valid} onStarted={started}>Train</JobButton>
          </div>
        </div>
        <p className="mt-3 text-xs text-muted-foreground">
          Overfit check: 10 + 10 patches, no augmentation; the train loss must fall below 0.1.
          {lastOverfit && (
            <> Last check ({lastOverfit.start ?? "—"}): <OverfitVerdict job={lastOverfit} />.</>
          )}
        </p>
      </Section>

      {loading ? <CardSkeleton rows={6} /> : (
        <Section
          title={live ? <span className="inline-flex items-center gap-2">Live · {activeType} <StatusPill status={active?.status ?? "running"} /></span> : <>Curves · {selRun ? runLabel(selRun) : selected}</>}
          description={live ? <span className="font-mono text-xs">{activeId}</span> : "Previous finished run in grey, compared at the same epoch."}
          action={activeId ? (
            <ToggleGroup type="single" size="sm" variant="outline" value={view} onValueChange={(v) => v && setView(v as "live" | "selected")}>
              <ToggleGroupItem value="live" className="px-2.5">Live job</ToggleGroupItem>
              <ToggleGroupItem value="selected" className="px-2.5">Selected run</ToggleGroupItem>
            </ToggleGroup>
          ) : undefined}
        >
          {live && activeType === "overfit1" ? (
            <OverfitMonitor jobId={activeId!} />
          ) : live ? (
            <LiveMonitor jobId={activeId!} job={active} runs={runs} />
          ) : (
            <RunMonitor runId={selected} runs={runs} />
          )}
          {live && <JobCard jobId={activeId!} title={activeType ?? "job"} className="mt-4" logClassName="h-40" />}
        </Section>
      )}

      <Section title="Run history" description="Every Stage 1 training run. Click a row to see its curves and Grad-CAM." action={<FreezeButton run={selRun} />}
        contentClassName="px-0 sm:px-4">
        {loading ? <div className="space-y-2 px-4">{Array.from({ length: 6 }, (_, i) => <Skeleton key={i} className="h-8 w-full" />)}</div> : (
          <RunHistoryTable runs={runs} selected={selected} onSelect={(id) => { onSelect(id); setView("selected") }} />
        )}
      </Section>

      {selRun && <SelectedGradcam run={selRun} />}
    </div>
  )
}

function OverfitVerdict({ job }: { job: JobMeta }) {
  const m = job.metrics ?? {}
  if (job.status !== "done") return <StatusPill status={job.status} />
  if (m.verdict === undefined) return <span>no verdict in the log</span>
  const ok = m.verdict === "OK"
  return (
    <span className={ok ? "text-success" : "text-destructive"}>
      final loss {typeof m.final_loss === "number" ? m.final_loss.toFixed(3) : String(m.final_loss)} · {ok ? "✓ OK" : "✗ NOT OK"}
    </span>
  )
}

// ---------- monitors ----------

type Row = Record<string, number | null | undefined>

function merge(cur: CurvePoint[], prev: CurvePoint[] | undefined, limit: number): Row[] {
  const by = new Map<number, Row>()
  for (const p of cur) by.set(p.epoch, { epoch: p.epoch, loss: p.train_loss, val_loss: p.val_loss, auc: p.val_auc })
  for (const p of prev ?? []) {
    if (p.epoch > limit) continue
    const r = by.get(p.epoch) ?? { epoch: p.epoch }
    r.prev_loss = p.train_loss
    r.prev_auc = p.val_auc
    by.set(p.epoch, r)
  }
  return [...by.values()].sort((a, b) => (a.epoch as number) - (b.epoch as number))
}

function Curves({ curve, prev, prevLabel, total, n, nCancer, live }: {
  curve: CurvePoint[]; prev?: CurvePoint[]; prevLabel?: string; total?: number | null; n?: number | null; nCancer?: number | null; live?: boolean
}) {
  const limit = Math.max(total ?? 0, curve.length)
  const data = merge(curve, prev, limit)
  const hasVal = curve.some((p) => p.val_loss !== undefined && p.val_loss !== null)
  const lossSeries: Series[] = [
    { key: "loss", name: "train loss", color: SERIES.current },
    ...(hasVal ? [{ key: "val_loss", name: "val loss", color: SERIES.current, dashed: true, width: 1.5 }] : []),
    ...(prev?.length ? [{ key: "prev_loss", name: `train loss · ${prevLabel}`, color: SERIES.previous }] : []),
  ]
  const aucSeries: Series[] = [
    { key: "auc", name: "val AUC", color: SERIES.current },
    ...(prev?.length ? [{ key: "prev_auc", name: `val AUC · ${prevLabel}`, color: SERIES.previous }] : []),
  ]
  const aucs = curve.map((p) => p.val_auc).filter((v): v is number => typeof v === "number")
  const last = curve.at(-1)
  const bestI = aucs.length ? aucs.indexOf(Math.max(...aucs)) : -1
  const base = lossBaseline(n, nCancer)
  const prevAt = last ? prev?.find((p) => p.epoch === last.epoch) : undefined

  if (!curve.length) {
    return live ? (
      <div className="space-y-2"><p className="text-sm text-muted-foreground">Waiting for the first epoch…</p><Skeleton className="h-52 w-full" /></div>
    ) : <p className="text-sm text-muted-foreground">No training curve (log.csv) for this run.</p>
  }
  return (
    <div className="space-y-4">
      <div className="grid gap-4 lg:grid-cols-2">
        <div>
          <div className="mb-1 text-xs text-muted-foreground">Loss per epoch</div>
          <CurveChart data={data} series={lossSeries} refLine={base !== null ? { y: base, label: `baseline ${base.toFixed(3)}` } : undefined} />
        </div>
        <div>
          <div className="mb-1 flex items-center gap-1.5 text-xs text-muted-foreground">Val AUC per epoch <SplitBadge split="val" /></div>
          <CurveChart data={data} series={aucSeries} refLine={{ y: 0.5, label: "chance" }} />
        </div>
      </div>
      <div className="grid grid-cols-2 gap-2 md:grid-cols-4">
        <Stat label="Epoch" hint={last?.train_loss !== undefined ? `train loss ${last.train_loss.toFixed(3)}` : undefined}>
          {last?.epoch ?? "—"}{total ? <span className="text-muted-foreground"> / {total}</span> : null}
        </Stat>
        <Stat label={<span className="inline-flex items-center gap-1">Best val AUC <SplitBadge split="val" /></span>}
          hint={bestI >= 0 ? `epoch ${curve.filter((p) => typeof p.val_auc === "number")[bestI].epoch}${prevAt?.val_auc !== undefined ? ` · prev ${auc(prevAt.val_auc)} at ep ${last!.epoch}` : ""}` : undefined}>
          {bestI >= 0 ? auc(aucs[bestI]) : "—"}
        </Stat>
        <Stat label="Mean of last 10 epochs" hint="steadier than the best epoch">{auc(mean(aucs.slice(-10)))}</Stat>
        <Stat label="Loss baseline ln2·2N−/N" hint={n ? `N ${num(n)}, N− ${num(n - (nCancer ?? 0))}` : "N unknown"}>
          {base !== null ? base.toFixed(3) : "—"}
        </Stat>
      </div>
      <p className="text-[11px] text-muted-foreground">Per-epoch val AUC has no CI; the Evaluate tab bootstraps one over patients.</p>
    </div>
  )
}

function LiveMonitor({ jobId, job, runs }: { jobId: string; job: JobMeta | null; runs: Stage1Run[] }) {
  const ev = useJobEvents(jobId)
  const fromEvents: CurvePoint[] = ev.history
    .filter((h) => h.epoch !== undefined)
    .map((h) => ({ epoch: Number(h.epoch), train_loss: num0(h.train_loss), val_loss: num0(h.val_loss), val_auc: num0(h.val_auc) }))
  const curve = fromEvents.length ? fromEvents : job?.curve ?? []
  const info = ev.history.find((h) => h.n_train !== undefined)
  const n = info ? Number(info.n_train) : numOrNull(job?.metrics?.n_train)
  const nc = info ? Number(info.n_train_cancer) : numOrNull(job?.metrics?.n_train_cancer)
  const total = numOrNull(ev.progress.total) ?? numOrNull(job?.env?.P5_EPOCHS)
  const prevRun = previousRun(runs, jobId, true)
  const prev = useStage1Run(prevRun?.id ?? null)
  return <Curves curve={curve} prev={prev.data?.curve} prevLabel={prevRun ? runLabel(prevRun) : undefined} total={total} n={n} nCancer={nc} live />
}

function RunMonitor({ runId, runs }: { runId: string; runs: Stage1Run[] }) {
  const run = runs.find((r) => r.id === runId)
  const d = useStage1Run(runId)
  const prevRun = previousRun(runs, runId, false)
  const prev = useStage1Run(prevRun?.id ?? null)
  if (d.isLoading) return <Skeleton className="h-60 w-full" />
  if (d.error) return <p className="text-sm text-destructive">{d.error.message}</p>
  return <Curves curve={d.data?.curve ?? []} prev={prev.data?.curve} prevLabel={prevRun ? runLabel(prevRun) : undefined}
    total={run?.epochs ?? null} n={run?.n_train} nCancer={run?.n_train_cancer} />
}

function OverfitMonitor({ jobId }: { jobId: string }) {
  const ev = useJobEvents(jobId)
  const data = ev.history.filter((h) => h.epoch !== undefined).map((h) => ({ epoch: Number(h.epoch), loss: Number(h.train_loss) }))
  const fin = ev.history.find((h) => h.verdict !== undefined)
  return (
    <div className="space-y-3">
      {data.length ? (
        <CurveChart data={data} series={[{ key: "loss", name: "train loss", color: SERIES.current }]} refLine={{ y: 0.1, label: "target 0.1" }} />
      ) : <Skeleton className="h-52 w-full" />}
      <div className="grid grid-cols-2 gap-2 md:grid-cols-3">
        <Stat label="Epoch">{data.at(-1)?.epoch ?? "—"}</Stat>
        <Stat label="Train loss">{data.at(-1)?.loss.toFixed(3) ?? "—"}</Stat>
        <Stat label="Verdict">
          {fin ? <span className={fin.verdict === "OK" ? "text-success" : "text-destructive"}>{fin.verdict === "OK" ? "✓ OK" : "✗ NOT OK"} ({Number(fin.final_loss).toFixed(3)})</span> : "running…"}
        </Stat>
      </div>
    </div>
  )
}

function SelectedGradcam({ run }: { run: Stage1Run }) {
  const d = useStage1Run(run.id)
  const gc = d.data?.gradcam
  return (
    <Section title={`Grad-CAM · ${runLabel(run)}`} description="The 16 fixed validation cancer patches. Compare runs with the slider on the Evaluate tab.">
      {d.isLoading ? <Skeleton className="h-40 w-full" /> : gc ? (
        <GradcamGrid run={run.id} gradcam={gc} version={run.date?.replace(/\D/g, "") || undefined} />
      ) : run.has_weights && run.status === "done" ? (
        <JobEmptyState message={<>No Grad-CAM for this run yet. The <code>gradcam</code> job makes it.</>} job="gradcam" args={{ run: run.id }} label="Compute Grad-CAM" />
      ) : (
        <p className="text-sm text-muted-foreground">{run.status === "running" ? "Available when training finishes." : "No weights on disk for this run."}</p>
      )}
    </Section>
  )
}

function num0(v: unknown): number | undefined {
  const n = Number(v)
  return v === undefined || v === null || !Number.isFinite(n) ? undefined : n
}
function numOrNull(v: unknown): number | null {
  return num0(v) ?? null
}
