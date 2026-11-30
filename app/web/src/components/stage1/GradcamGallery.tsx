import { ImageOff } from "lucide-react"
import { useEffect, useMemo, useState } from "react"
import { CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts"
import { Section } from "@/components/common"
import { JobButton } from "@/components/jobs/JobButton"
import { Skeleton } from "@/components/ui/skeleton"
import { Slider } from "@/components/ui/slider"
import { img, useStage1Run } from "@/lib/api"
import { HEAT } from "@/lib/colors"
import { score } from "@/lib/format"
import type { GradcamResult, Stage1Run } from "@/lib/types"
import { byDate, JobEmptyState, runLabel, useRunDetails } from "./shared"

/** The 16 fixed validation cancer patches with the run's Grad-CAM overlay (single-hue orange). */
export function GradcamGrid({ run, gradcam, version }: { run: string; gradcam: GradcamResult; version?: string | number }) {
  return (
    <div className="grid grid-cols-2 gap-3 min-[420px]:grid-cols-4 lg:grid-cols-8">
      {gradcam.tiles.map((t) => <CamTile key={`${run}-${t.i}`} src={img.gradcam(run, t.i, version)} tile={t} />)}
    </div>
  )
}

function CamTile({ src, tile }: { src: string; tile: GradcamResult["tiles"][number] }) {
  const [broken, setBroken] = useState(false)
  return (
    <figure className="min-w-0 space-y-1">
      <div className="aspect-square w-full overflow-hidden rounded-md bg-black">
        {broken ? (
          <div className="flex size-full flex-col items-center justify-center gap-1 bg-muted text-[10px] text-muted-foreground"><ImageOff className="size-4" /> missing</div>
        ) : (
          <img src={src} alt={tile.file} loading="lazy" className="size-full object-cover" onError={() => setBroken(true)} />
        )}
      </div>
      <figcaption className="space-y-0.5 text-[10px] leading-tight">
        <div className="truncate font-mono text-muted-foreground" title={tile.file}>{tile.file.replace(/\.npy$/, "")}</div>
        <div className="tabular">score {score(tile.score)} · centre {score(tile.centre)}</div>
      </figcaption>
    </figure>
  )
}

/** Evaluate tab: gallery with a run slider, a "compute" button for runs without, and the centre score per run. */
export function GradcamGallery({ runs, selected }: { runs: Stage1Run[]; selected: string }) {
  const withCam = useMemo(() => byDate(runs.filter((r) => r.has_gradcam)), [runs])
  const without = runs.filter((r) => !r.has_gradcam && r.has_weights && r.status !== "running")
  const [idx, setIdx] = useState(0)
  const camKey = withCam.map((r) => r.id).join(",")
  useEffect(() => {
    const ids = camKey ? camKey.split(",") : []
    const i = ids.indexOf(selected)
    setIdx(i >= 0 ? i : Math.max(0, ids.length - 1))
  }, [selected, camKey])
  const cur = withCam[Math.min(idx, withCam.length - 1)]
  const detail = useStage1Run(cur?.id ?? null)
  const gc = detail.data?.gradcam
  const selectedRun = runs.find((r) => r.id === selected)

  return (
    <Section
      title="Grad-CAM"
      description="The same 16 validation cancer patches for every run. Orange = where the model looks; centre score = share of heat in the central 24 mm (uniform ≈ 0.05)."
      action={without.length > 1 ? (
        <JobButton job="gradcam" args={{ runs: without.map((r) => r.id) }} size="sm" variant="outline">Compute for {without.length} runs</JobButton>
      ) : undefined}
    >
      <div className="space-y-4">
        {selectedRun && !selectedRun.has_gradcam && (
          selectedRun.has_weights ? (
            <JobEmptyState message={<>No Grad-CAM for <b className="text-foreground">{runLabel(selectedRun)}</b> yet. The <code>gradcam</code> job makes it.</>}
              job="gradcam" args={{ run: selected }} label="Compute Grad-CAM" />
          ) : (
            <p className="text-sm text-muted-foreground">{runLabel(selectedRun)} has no weights on disk, so no Grad-CAM.</p>
          )
        )}
        {withCam.length > 0 && (
          <>
            <div className="space-y-2">
              <div className="flex flex-wrap items-baseline justify-between gap-2 text-sm">
                <span>Run <b>{cur ? runLabel(cur) : "—"}</b> <span className="text-muted-foreground">({idx + 1} / {withCam.length} with Grad-CAM)</span></span>
                {gc && <span className="tabular text-muted-foreground">mean centre score <b className="text-foreground">{gc.centre_mean.toFixed(2)}</b></span>}
              </div>
              {withCam.length > 1 && (
                <Slider min={0} max={withCam.length - 1} step={1} value={[idx]} onValueChange={(v) => setIdx(v[0])} aria-label="Run" />
              )}
            </div>
            {detail.isLoading || !gc ? (
              <div className="grid grid-cols-2 gap-3 min-[420px]:grid-cols-4 lg:grid-cols-8">{Array.from({ length: 16 }, (_, i) => <Skeleton key={i} className="aspect-square w-full" />)}</div>
            ) : (
              <GradcamGrid run={cur.id} gradcam={gc} version={cur.date?.replace(/\D/g, "") || undefined} />
            )}
          </>
        )}
        <CentreChart runs={runs} current={cur?.id} />
      </div>
    </Section>
  )
}

/** Centre score per run (date order): app Grad-CAM where computed, else the value the old dashboard stored. */
function CentreChart({ runs, current }: { runs: Stage1Run[]; current?: string }) {
  const ordered = byDate(runs.filter((r) => r.has_gradcam || (r.centre !== null && r.centre !== undefined)))
  const details = useRunDetails(ordered.filter((r) => r.has_gradcam).map((r) => r.id))
  const camOf = new Map(details.map((q) => [q.data?.run?.id, q.data?.gradcam?.centre_mean]))
  const data = ordered.map((r) => {
    const app = r.has_gradcam ? camOf.get(r.id) : undefined
    return { name: runLabel(r), id: r.id, centre: app ?? r.centre ?? null, src: app !== undefined ? "app Grad-CAM" : "dashboard" }
  }).filter((d) => d.centre !== null)
  if (data.length < 2) return null
  const curName = data.find((d) => d.id === current)?.name
  return (
    <div>
      <div className="mb-1 text-xs text-muted-foreground">Centre score per run</div>
      <ResponsiveContainer width="100%" height={160}>
        <LineChart data={data} margin={{ top: 8, right: 16, bottom: 4, left: 0 }}>
          <CartesianGrid stroke="var(--border)" strokeDasharray="2 4" vertical={false} />
          <XAxis dataKey="name" stroke="var(--muted-foreground)" fontSize={10} tickLine={false} interval="preserveStartEnd" tickFormatter={(v: string) => v.replace(/^(dashboard|app) /, "")} />
          <YAxis domain={[0, 1]} stroke="var(--muted-foreground)" fontSize={11} tickLine={false} width={32} tickFormatter={(v) => (+v).toFixed(1)} />
          <ReferenceLine y={0.05} stroke="var(--muted-foreground)" strokeDasharray="4 4" label={{ value: "uniform", position: "insideBottomRight", fontSize: 10, fill: "var(--muted-foreground)" }} />
          {curName && <ReferenceLine x={curName} stroke={HEAT} strokeDasharray="3 3" />}
          <Tooltip contentStyle={{ background: "var(--popover)", border: "1px solid var(--border)", borderRadius: 8, fontSize: 12 }}
            formatter={(v, _n, p) => [typeof v === "number" ? v.toFixed(3) : String(v), `centre score (${(p.payload as { src: string }).src})`]} />
          <Line dataKey="centre" stroke={HEAT} strokeWidth={2} dot={{ r: 3, fill: HEAT }} isAnimationActive={false} />
        </LineChart>
      </ResponsiveContainer>
    </div>
  )
}
