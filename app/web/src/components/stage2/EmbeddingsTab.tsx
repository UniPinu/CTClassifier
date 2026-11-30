// Step 4b: frozen Stage 1 embeddings. Status, sanity card, headroom chart, embedding explorer.
import { AlertTriangle, CheckCircle2 } from "lucide-react"
import { useState } from "react"
import { useNavigate } from "react-router-dom"
import { AucText, CardSkeleton, EmptyState, KV, Section, SplitBadge } from "@/components/common"
import { CiBars } from "@/components/charts/charts"
import { JobButton } from "@/components/jobs/JobButton"
import { JobCard } from "@/components/jobs/LogView"
import { Switch } from "@/components/ui/switch"
import { useApi } from "@/lib/api"
import { ARCH } from "@/lib/colors"
import { auc, num, signed } from "@/lib/format"
import type { EmbeddingsSummary, ExplorerData, HeadroomRow } from "@/lib/types"
import { EmbeddingScatter } from "./EmbeddingScatter"

const triple = (t: [number, number, number] | null) => (t ? { auc: t[0], lo: t[1], hi: t[2] } : null)

export function EmbeddingsTab() {
  const s = useApi<EmbeddingsSummary>("/stage2/embeddings/summary", { refetchInterval: 30_000 })
  const [jobId, setJobId] = useState<string | null>(null)
  return (
    <div className="space-y-4">
      {s.isLoading || !s.data ? (
        <div className="grid gap-4 lg:grid-cols-2"><CardSkeleton rows={4} /><CardSkeleton rows={4} /></div>
      ) : (
        <div className="grid gap-4 lg:grid-cols-2">
          <StatusCard s={s.data} onStarted={setJobId} />
          <SanityCard s={s.data} />
        </div>
      )}
      {jobId && <JobCard jobId={jobId} title="embed (step 4b)" logClassName="h-40" />}
      {s.data?.exists && (
        <>
          <HeadroomCard />
          <ExplorerCard />
        </>
      )}
    </div>
  )
}

function StatusCard({ s, onStarted }: { s: EmbeddingsSummary; onStarted: (id: string) => void }) {
  return (
    <Section
      title="Step 4b · embeddings"
      description={<>The frozen Stage 1 encoder (<span style={{ color: ARCH.frozen.fg }}>purple</span>) embeds every track cube: centre crop, 8 augmentations and the Stage 1 score.</>}
      action={<JobButton job="embed" size="sm" variant={s.exists ? "outline" : "default"} onStarted={onStarted}>Run embed</JobButton>}
    >
      {!s.exists ? (
        <EmptyState message="No embeddings yet. Run step 4b (tracks/embeddings.npz)." job="embed" jobLabel="Run embed" />
      ) : (
        <div className="space-y-1">
          <KV k="File" v="tracks/embeddings.npz" mono />
          <KV k="Cubes embedded" v={num(s.n)} />
          <KV k="Updated" v={s.updated ?? "—"} />
          <KV k="Up to date" v={s.stale ? (
            <span className="inline-flex items-center gap-1 text-warning"><AlertTriangle className="size-3.5" /> stale: tracks.csv is newer, re-run embed</span>
          ) : (
            <span className="inline-flex items-center gap-1 text-success"><CheckCircle2 className="size-3.5" /> newer than tracks.csv</span>
          )} />
        </div>
      )}
    </Section>
  )
}

function SanityCard({ s }: { s: EmbeddingsSummary }) {
  const ref = triple(s.ref)
  const anc = triple(s.anchor)
  const diff = ref && anc ? anc.auc - ref.auc : null
  const bad = diff !== null && Math.abs(diff) > 0.05
  return (
    <Section title="Sanity check" description="Stage 1 AUC (cancer vs benign) on the anchor cubes of validation tracks should be close to its validation AUC on patches.">
      {!ref && !anc ? (
        <EmptyState message="No sanity numbers yet. Run step 4b (checks/stage2_embed.json)." job="embed" jobLabel="Run embed" />
      ) : (
        <div className="space-y-3">
          <div className="grid gap-3 sm:grid-cols-2">
            <div className="rounded-lg border p-3">
              <div className="text-xs text-muted-foreground">Stage 1 · val patches</div>
              <AucText v={ref} split="val" big />
            </div>
            <div className="rounded-lg border p-3">
              <div className="text-xs text-muted-foreground">Stage 1 · val anchor cubes</div>
              <AucText v={anc} split="val" big />
            </div>
          </div>
          {diff !== null && (
            <p className={`flex items-center gap-1.5 text-sm ${bad ? "text-warning" : "text-success"}`}>
              {bad ? <AlertTriangle className="size-4" /> : <CheckCircle2 className="size-4" />}
              Difference {signed(diff)} {bad
                ? "is more than 0.05: the track cubes may not be cropped like the step 2 patches."
                : "is within 0.05: the track cubes look like the patches Stage 1 was validated on."}
            </p>
          )}
        </div>
      )}
    </Section>
  )
}

function HeadroomCard() {
  const q = useApi<{ headroom: HeadroomRow[]; ref: [number, number, number] | null }>("/stage2/headroom")
  if (q.isLoading) return <CardSkeleton rows={4} />
  const rows = (q.data?.headroom ?? []).filter((r) => r.auc !== undefined && r.auc !== null)
  const lo = Math.min(...rows.map((r) => r.lo ?? r.auc!), q.data?.ref?.[1] ?? 1)
  const domain: [number, number] = [Math.max(0, Math.floor((lo - 0.05) * 20) / 20), 1]
  const ref = q.data?.ref
  return (
    <Section
      title="Headroom: Stage 1 by years before the anchor"
      description="Stage 1 AUC, cancer vs benign cubes at the same offset (years_before = anchor_yr − study_yr). A drop one screening back is the room Stage 2 can fill."
      action={<SplitBadge split="val" />}
    >
      {rows.length === 0 ? (
        <EmptyState message="No headroom numbers yet. Run step 4b." job="embed" jobLabel="Run embed" />
      ) : (
        <div className="grid gap-4 lg:grid-cols-[1fr_260px]">
          <CiBars domain={domain} rows={rows.map((r) => ({
            name: r.years_before === 0 ? "at anchor (0)" : `${r.years_before} year${r.years_before > 1 ? "s" : ""} back`,
            value: r.auc!, lo: r.lo ?? r.auc!, hi: r.hi ?? r.auc!, color: ARCH.frozen.fg,
          }))} />
          <div className="space-y-1 text-sm">
            {rows.map((r) => (
              <KV key={r.years_before} k={`${r.years_before} y back`}
                v={<span className="tabular">{auc(r.auc)} <span className="text-xs text-muted-foreground">({num(r.n_cancer)} c / {num(r.n_benign)} b)</span></span>} />
            ))}
            {ref && <KV k="val patches (reference)" v={auc(ref[0])} />}
            <p className="pt-1 text-xs text-muted-foreground">Bars: AUC with 95% bootstrap CI (patients). c = cancer cubes, b = benign cubes.</p>
          </div>
        </div>
      )}
    </Section>
  )
}

function ExplorerCard() {
  const navigate = useNavigate()
  const q = useApi<ExplorerData | null>("/stage2/explorer")
  const [paths, setPaths] = useState(true)
  return (
    <Section
      title="Embedding explorer"
      description="x = Stage 1 logit (the cancer direction), y = PC1 of the frozen embeddings. Points are the newest cube of every track; 30 random tracks are drawn oldest → newest. Click a point to open the patient."
      action={
        <label className="flex items-center gap-2 text-xs text-muted-foreground">
          <Switch checked={paths} onCheckedChange={setPaths} size="sm" /> paths
        </label>
      }
    >
      {q.isLoading ? (
        <div className="h-[420px] animate-pulse rounded-md bg-muted" />
      ) : !q.data ? (
        <EmptyState message="No explorer data: embeddings missing or out of date with tracks.csv. Run step 4b." job="embed" jobLabel="Run embed" />
      ) : (
        <>
          <EmbeddingScatter data={q.data} showPaths={paths} onOpen={(pid) => navigate(`/patients/${pid}`)} />
          <p className="mt-1 text-xs text-muted-foreground">{num(q.data.points.length)} tracks, all splits. The axes cover 99% of points; the rest sit on the border.</p>
        </>
      )}
    </Section>
  )
}
