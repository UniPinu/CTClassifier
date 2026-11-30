import { AucText, CardSkeleton, KindDot, MetricCard, Section, SplitBadge } from "@/components/common"
import { Histogram, RocChart } from "@/components/charts/charts"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { useStage1Run } from "@/lib/api"
import { KIND } from "@/lib/colors"
import { auc, ci, num, pct } from "@/lib/format"
import type { Kind, Metrics, MetricGroup, Stage1Run } from "@/lib/types"
import { GradcamGallery } from "./GradcamGallery"
import { byDate, JobEmptyState, runLabel } from "./shared"

const CARDS: { key: MetricGroup; title: string; color: string }[] = [
  { key: "all", title: "AUC · all patches", color: KIND.cancer },
  { key: "vs_benign", title: "AUC · cancer vs benign", color: KIND.benign },
  { key: "vs_random", title: "AUC · cancer vs random", color: KIND.random },
]
const BREAKDOWN: { key: MetricGroup; group: string; label: string }[] = [
  { key: "newest_vs_benign", group: "Stage", label: "newest box vs benign" },
  { key: "precursor_vs_benign", group: "Stage", label: "precursor (earlier year) vs benign" },
  { key: "solid_vs_benign", group: "Density", label: "solid (centre > −400 HU) vs benign" },
  { key: "subsolid_vs_benign", group: "Density", label: "subsolid vs benign" },
]

export function EvaluateTab({ runs, loading, selected, onSelect }: { runs: Stage1Run[]; loading: boolean; selected: string; onSelect: (id: string) => void }) {
  const d = useStage1Run(selected)
  const run = runs.find((r) => r.id === selected) ?? d.data?.run ?? undefined
  const m = d.data?.metrics ?? null
  const options = byDate(runs).reverse()
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center gap-3">
        <Select value={selected} onValueChange={onSelect}>
          <SelectTrigger className="w-full max-w-sm sm:w-80" aria-label="Run"><SelectValue placeholder="Pick a run" /></SelectTrigger>
          <SelectContent position="popper">
            {options.map((r) => (
              <SelectItem key={r.id} value={r.id}>
                {runLabel(r)} <span className="tabular text-xs text-muted-foreground">· best {auc(r.best_val_auc)}{r.has_metrics ? " · evaluated" : ""}</span>
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
        <span className="inline-flex items-center gap-1.5 text-xs text-muted-foreground">
          Validation split only <SplitBadge split="val" /> · the test split is evaluated once, on Run &amp; Test.
        </span>
      </div>

      {loading || d.isLoading ? (
        <div className="grid gap-4 md:grid-cols-3"><CardSkeleton /><CardSkeleton /><CardSkeleton /></div>
      ) : d.error ? (
        <p className="text-sm text-destructive">{d.error.message}</p>
      ) : !m ? (
        run?.has_weights === false ? (
          <p className="rounded-lg border border-dashed p-4 text-sm text-muted-foreground">{runLabel(selected)} has no weights on disk, so it cannot be evaluated.</p>
        ) : run?.status === "running" ? (
          <p className="rounded-lg border border-dashed p-4 text-sm text-muted-foreground">Training is still running. Evaluate it when it finishes.</p>
        ) : (
          <JobEmptyState
            message={<>No validation metrics for <b className="text-foreground">{runLabel(selected)}</b> yet. The <code>eval1</code> job (evaluate.py on the val split) computes them.</>}
            job="eval1" args={{ run: selected }} label="Evaluate on val" />
        )
      ) : (
        <MetricsView m={m} />
      )}

      {!loading && <GradcamGallery runs={runs} selected={selected} />}
    </div>
  )
}

function MetricsView({ m }: { m: Metrics }) {
  const kinds: Kind[] = ["cancer", "benign", "random"]
  return (
    <>
      <div className="grid gap-4 md:grid-cols-3">
        {CARDS.map((c) => {
          const g = m.groups[c.key]
          return (
            <MetricCard key={c.key} title={<span className="inline-flex items-center gap-1.5"><span className="inline-block h-0.5 w-3" style={{ background: c.color }} /> {c.title}</span>}
              footer={<span className="tabular">spec @ 90% sens <b className="text-foreground">{pct(g?.spec90, 1)}</b> · {num(g?.n_cancer)} cancers / {num(g?.n)} patches</span>}>
              <AucText v={g} split={m.split} big />
            </MetricCard>
          )
        })}
      </div>

      <div className="grid gap-4 lg:grid-cols-2">
        <Section title="ROC" description={<span className="inline-flex items-center gap-1.5">Bootstrap 95% CI over patients in the cards. <SplitBadge split={m.split} /></span>}>
          <RocChart curves={[
            { name: `all ${auc(m.groups.all?.auc)}`, color: KIND.cancer, points: m.roc.all ?? [] },
            { name: `vs benign ${auc(m.groups.vs_benign?.auc)}`, color: KIND.benign, points: m.roc.vs_benign ?? [] },
            { name: `vs random ${auc(m.groups.vs_random?.auc)}`, color: KIND.random, points: m.roc.vs_random ?? [] },
          ].filter((c) => c.points.length)} />
        </Section>
        <Section title="Breakdown" description="Cancer patches by stage and by density, each against all benign val patches." contentClassName="px-0 sm:px-4">
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Cancer patches</TableHead>
                <TableHead className="text-right">AUC [95% CI]</TableHead>
                <TableHead className="text-right">n cancer</TableHead>
                <TableHead className="text-right">spec @ 90% sens</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {BREAKDOWN.map((b) => {
                const g = m.groups[b.key]
                return (
                  <TableRow key={b.key}>
                    <TableCell className="whitespace-normal">
                      <span className="text-[11px] text-muted-foreground uppercase">{b.group}</span>
                      <div>{b.label}</div>
                    </TableCell>
                    <TableCell className="tabular text-right">
                      <b>{auc(g?.auc)}</b> <span className="text-xs text-muted-foreground">{ci(g?.lo, g?.hi)}</span>
                    </TableCell>
                    <TableCell className="tabular text-right">{num(g?.n_cancer)}</TableCell>
                    <TableCell className="tabular text-right">{pct(g?.spec90, 1)}</TableCell>
                  </TableRow>
                )
              })}
            </TableBody>
          </Table>
          <p className="mt-2 px-4 text-xs text-muted-foreground sm:px-0">
            Precursor = a cancer patch from an earlier screening than the patient's newest cancer patch. {num(m.n_cancer)} cancers of {num(m.n)} val patches. <SplitBadge split={m.split} />
          </p>
        </Section>
      </div>

      <Section title="Score distribution" description={<span className="inline-flex items-center gap-1.5">Model score per val patch, by kind (score, not a probability). <SplitBadge split={m.split} /></span>}>
        <div className="grid gap-4 md:grid-cols-3">
          {kinds.map((k) => (
            <div key={k}>
              <div className="mb-1 flex items-center gap-1.5 text-xs text-muted-foreground">
                <KindDot kind={k} /> {k} · n {num((m.hist[k] ?? []).reduce((a, b) => a + b, 0))}
              </div>
              <Histogram bins={m.bins.map((b) => +b.toFixed(3))} series={[{ name: k, color: KIND[k], counts: m.hist[k] ?? [] }]} height={170} xLabel="score" />
            </div>
          ))}
        </div>
      </Section>
    </>
  )
}
