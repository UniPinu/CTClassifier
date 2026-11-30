import { Check, Copy } from "lucide-react"
import { useState, type ReactNode } from "react"
import { Button } from "@/components/ui/button"
import { img } from "@/lib/api"
import { cn } from "@/lib/utils"
import { TITLES } from "./PipelineFlow"
import type { NodeKind } from "./nodes"
import type { NodeState } from "./runState"

function CopyButton({ text }: { text: string }) {
  const [ok, setOk] = useState(false)
  return (
    <Button size="icon-xs" variant="ghost" aria-label="Copy" onClick={() => {
      navigator.clipboard?.writeText(text).then(() => { setOk(true); setTimeout(() => setOk(false), 1200) }).catch(() => {})
    }}>
      {ok ? <Check /> : <Copy />}
    </Button>
  )
}

function Img({ src, label, pixel }: { src?: string; label: string; pixel?: boolean }) {
  if (!src) return null
  return (
    <figure className="space-y-1">
      <img src={img.b64(src)} alt={label} className={cn("w-full rounded-md bg-black", pixel && "[image-rendering:pixelated]")} />
      <figcaption className="text-center text-[11px] text-muted-foreground">{label}</figcaption>
    </figure>
  )
}

const fmt = (v: unknown) => (typeof v === "number" ? (Number.isInteger(v) ? String(v) : v.toFixed(4)) : v === null || v === undefined ? "—" : String(v))

function VectorBlock({ title, vec, diverging }: { title: string; vec: number[]; diverging?: boolean }) {
  const [open, setOpen] = useState(false)
  const max = Math.max(...vec.map(Math.abs), 1e-6)
  const top = vec.map((v, i) => [i, v] as const).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])).slice(0, 10)
  return (
    <div className="space-y-1.5">
      <div className="flex items-center justify-between text-xs font-medium">{title} <span className="flex items-center text-muted-foreground">{vec.length} values<CopyButton text={JSON.stringify(vec)} /></span></div>
      <div className="flex h-5 w-full overflow-hidden rounded-sm">
        {vec.map((v, i) => {
          const t = diverging ? Math.max(-1, Math.min(1, v)) : Math.max(0, v) / max
          const bg = diverging
            ? t < 0 ? `color-mix(in oklch, #2a78d6 ${-t * 100}%, #e1e1e1)` : `color-mix(in oklch, #eb6834 ${t * 100}%, #e1e1e1)`
            : `color-mix(in oklch, #534AB7 ${t * 100}%, #f3f2fd)`
          return <div key={i} className="h-full flex-1" style={{ background: bg }} title={`${i}: ${v.toFixed(3)}`} />
        })}
      </div>
      <div className="flex flex-wrap gap-1">
        {top.map(([i, v]) => <span key={i} className="rounded bg-muted px-1 font-mono text-[10px]">{i}: {v.toFixed(2)}</span>)}
      </div>
      <button type="button" className="text-[11px] text-muted-foreground underline" onClick={() => setOpen((o) => !o)}>{open ? "hide" : "show"} full vector</button>
      {open && <pre className="max-h-40 overflow-auto rounded bg-muted p-2 font-mono text-[10px]">{vec.map((v, i) => `${i}\t${v.toFixed(4)}`).join("\n")}</pre>}
    </div>
  )
}

export function kindOf(local: string): NodeKind | "walk" | "anchor" {
  if (local.startsWith("walk:")) return "walk"
  if (local === "anchor") return "anchor"
  return local.split(":")[0] as NodeKind
}

export function titleOf(local: string) {
  const k = kindOf(local)
  if (k === "walk") return `Walk back ${local.slice(5).replace("->", " → ")}`
  if (k === "anchor") return "Anchor lesion"
  const yr = local.includes(":") ? ` ${local.split(":")[1]}` : ""
  return `${TITLES[k]}${yr}`
}

export function NodeInspector({ local, st, hideOutcome }: { local: string | null; st: NodeState | undefined; hideOutcome: boolean }) {
  if (!local) return <p className="text-sm text-muted-foreground">Click a node or a walk-back label to see its details.</p>
  const kind = kindOf(local)
  const v = st?.values ?? {}
  const imgs = st?.images ?? {}
  const hidden = kind === "outcome" && hideOutcome
  let images: ReactNode = null
  if (kind === "cube") images = <div className="grid grid-cols-3 gap-2"><Img src={imgs.axial} label="axial" /><Img src={imgs.coronal} label="coronal" /><Img src={imgs.sagittal} label="sagittal" /></div>
  if (kind === "enc") images = <Img src={imgs.gradcam} label="Grad-CAM (orange = where the score came from)" />
  if (kind === "anchor") images = imgs.slice ? (
    <div className="grid grid-cols-2 gap-2">
      <Img src={imgs.slice} label="1. slice" /><Img src={imgs.lung_side} label="2. lung side" pixel />
      <Img src={imgs.solid} label="3. solid > −400 HU" pixel /><Img src={imgs.opened} label="4. after opening" pixel />
    </div>
  ) : <p className="text-xs text-muted-foreground">Blob-finder stages are shown in live mode (they need the whole scan).</p>
  if (kind === "walk") images = imgs.template ? (
    <div className="grid grid-cols-2 gap-2"><Img src={imgs.template} label="48 mm template (newer scan)" /><Img src={imgs.match} label="best match (earlier scan)" /></div>
  ) : <p className="text-xs text-muted-foreground">The template images are shown in live mode; cached mode reads the stored match values.</p>
  if (kind === "emb" || kind === "gru") images = <Img src={imgs.strip} label={kind === "emb" ? "128-cell heat strip (≥ 0)" : "h_t (−1…1)"} pixel />

  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between">
        <h3 className="text-sm font-semibold">{titleOf(local)}</h3>
        <span className="font-mono text-[11px] text-muted-foreground">{st?.status ?? "idle"}</span>
      </div>
      {st?.error && <p className="rounded-md bg-destructive/10 p-2 text-xs text-destructive">{st.error}</p>}
      {!hidden && images}
      {hidden ? <p className="text-sm text-muted-foreground">The outcome is hidden until the run finishes.</p> : (
        <div className="divide-y text-xs">
          {Object.entries(v).filter(([k]) => k !== "top10").map(([k, val]) => (
            <div key={k} className="flex items-center justify-between gap-2 py-1">
              <span className="text-muted-foreground">{k}</span>
              <span className="flex min-w-0 items-center gap-0.5"><span className="truncate font-mono tabular" title={fmt(val)}>{fmt(val)}</span><CopyButton text={fmt(val)} /></span>
            </div>
          ))}
        </div>
      )}
      {kind === "emb" && st?.vector && <VectorBlock title="embedding e" vec={st.vector} />}
      {kind === "gru" && st?.vector && (
        <>
          <VectorBlock title="hidden state hₜ" vec={st.vector} diverging />
          {st.z && <VectorBlock title="update gate zₜ (0…1)" vec={st.z} />}
          {st.r && <VectorBlock title="reset gate rₜ (0…1)" vec={st.r} />}
        </>
      )}
      {kind === "stage1" && st?.per_year && (
        <div className="text-xs">{st.per_year.map((p) => <div key={p.yr} className="flex justify-between"><span>T{p.yr}</span><span className="tabular">{p.score.toFixed(3)}</span></div>)}</div>
      )}
      {kind === "tracker" && typeof v.pred_csv_score === "number" && (
        <p className="rounded-md bg-muted p-2 text-[11px] text-muted-foreground">
          Check: step4_tracker.py gave {Number(v.pred_csv_score).toFixed(4)} for this window (stage2_pred CSV). This run: {Number(v.score).toFixed(4)}.
        </p>
      )}
      {kind === "outcome" && !hidden && st?.details && (
        <div className="space-y-1 text-xs">
          <div className="font-medium">nlst_canc</div>
          {st.details.cancers.length ? st.details.cancers.map((c, i) => (
            <pre key={i} className="overflow-auto rounded bg-muted p-2 font-mono text-[10px]">{JSON.stringify(c, null, 1)}</pre>
          )) : <p className="text-muted-foreground">No cancer record. Cancer-free for {fmt(st.details.canc_free_days)} days.</p>}
        </div>
      )}
    </div>
  )
}
