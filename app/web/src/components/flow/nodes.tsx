import { BaseEdge, EdgeLabelRenderer, getBezierPath, Handle, Position, type EdgeProps, type NodeProps } from "@xyflow/react"
import { AlertCircle, Loader2, Snowflake } from "lucide-react"
import type { ReactNode } from "react"
import { img } from "@/lib/api"
import { ARCH, CONTROL, KIND } from "@/lib/colors"
import { cn } from "@/lib/utils"
import type { NodeState } from "./runState"

export type NodeKind = "scan" | "cube" | "enc" | "emb" | "gru" | "stage1" | "tracker" | "outcome"
export const PALETTE: Record<NodeKind, "data" | "frozen" | "trained"> = {
  scan: "data", cube: "data", stage1: "data", enc: "frozen", emb: "frozen", gru: "trained", tracker: "trained", outcome: "data",
}

const n = (v: unknown, d = 2) => (typeof v === "number" ? v.toFixed(d) : v === null || v === undefined ? "—" : String(v))

function Row({ k, v }: { k: string; v: ReactNode }) {
  return <div className="flex min-w-0 justify-between gap-2"><span className="shrink-0 text-muted-foreground">{k}</span><span className="tabular truncate text-right">{v}</span></div>
}

function MiniLine({ points }: { points: { yr: number; score: number }[] }) {
  if (points.length < 2) return null
  const w = 120, h = 30
  const xs = (i: number) => 4 + (i * (w - 8)) / (points.length - 1)
  const ys = (v: number) => h - 4 - v * (h - 8)
  return (
    <svg width={w} height={h} className="overflow-visible">
      <polyline fill="none" stroke={ARCH.frozen.fg} strokeWidth={2} points={points.map((p, i) => `${xs(i)},${ys(p.score)}`).join(" ")} />
      {points.map((p, i) => (
        <g key={p.yr}>
          <circle cx={xs(i)} cy={ys(p.score)} r={2.5} fill={ARCH.frozen.fg} />
          <text x={xs(i)} y={h + 8} fontSize={9} textAnchor="middle" fill="currentColor" opacity={0.6}>T{p.yr}</text>
        </g>
      ))}
    </svg>
  )
}

/** The content of one node when done. Shared by the React Flow node and the vertical stepper. */
export function NodeBody({ kind, st, anchor, hideOutcome }: { kind: NodeKind; st: NodeState | undefined; anchor?: NodeState; hideOutcome?: boolean }) {
  const v = st?.values ?? {}
  if (!st || st.status !== "done") {
    if (st?.status === "failed") return <div className="text-[11px] text-destructive">{String(st.error ?? v.error ?? "failed")}</div>
    return null
  }
  switch (kind) {
    case "scan":
      return (
        <div className="space-y-0.5 text-[11px]">
          <Row k="series" v={<span className="font-mono">{String(v.series ?? "—")}</span>} />
          <Row k="slices · thick" v={`${n(v.slices, 0)} · ${n(v.thickness_mm, 1)} mm`} />
          <Row k="kernel" v={String(v.kernel ?? "—")} />
          <Row k="scanner" v={String(v.manufacturer ?? "—").replace(" MEDICAL SYSTEMS", "")} />
          <Row k="size · time" v={`${n(v.mb, 0)} MB · ${v.seconds !== undefined ? `${v.seconds} s` : "cached"}`} />
          {anchor?.status === "done" && (
            <div className="mt-1 rounded-md border border-dashed px-1.5 py-1 text-[10px]" style={{ borderColor: KIND.cancer }}>
              <b style={{ color: KIND.cancer }}>● anchor</b> {String(anchor.values?.source ?? "")}<br />
              {anchor.values?.lobe ? `${anchor.values.lobe} · ` : ""}{anchor.values?.recorded_size_mm ? `rec ${n(anchor.values.recorded_size_mm, 0)} mm · ` : ""}
              {anchor.values?.blob_size_mm ? `blob ${n(anchor.values.blob_size_mm, 0)} mm` : anchor.values?.size_mm ? `${n(anchor.values.size_mm, 0)} mm` : ""}
              <span className="block font-mono">({String(anchor.values?.z)}, {String(anchor.values?.y)}, {String(anchor.values?.x)})</span>
            </div>
          )}
        </div>
      )
    case "cube":
      return (
        <div className="flex items-center gap-2 text-[11px]">
          {st.images?.axial && <img src={img.b64(st.images.axial)} width={72} height={72} className="rounded bg-black" alt="cube" />}
          <div className="space-y-0.5">
            <div className="font-mono">({String(v.z)}, {String(v.y)}, {String(v.x)})</div>
            <div className="text-muted-foreground">{n(v.hu_centre, 0)} HU</div>
          </div>
        </div>
      )
    case "enc":
      return <div className="flex items-center gap-1 text-[11px]"><Snowflake className="size-3" /> frozen · same weights · {n(v.ms, 0)} ms</div>
    case "emb":
      return (
        <div className="space-y-1 text-[11px]">
          {st.images?.strip && <img src={img.b64(st.images.strip)} className="h-3 w-full rounded-sm [image-rendering:pixelated]" alt="embedding" />}
          <Row k="logit w·e+b" v={n(v.logit)} />
          <Row k="‖eₜ − eₜ₋₁‖" v={v.change === null || v.change === undefined ? "—" : n(v.change)} />
        </div>
      )
    case "gru":
      return (
        <div className="space-y-1 text-[11px]">
          {st.images?.strip && <img src={img.b64(st.images.strip)} className="h-3 w-full rounded-sm [image-rendering:pixelated]" alt="h_t" />}
          <Row k="update gate z̄ₜ" v={n(v.z_mean)} />
        </div>
      )
    case "stage1":
      return (
        <div className="flex items-end justify-between gap-2">
          <div><div className="text-2xl font-semibold tabular">{n(v.score, 2)}</div><div className="text-[10px] text-muted-foreground">newest cube score</div></div>
          {st.per_year && <MiniLine points={st.per_year} />}
        </div>
      )
    case "tracker": {
      const d = typeof v.delta === "number" ? v.delta : null
      return (
        <div>
          <div className="flex items-baseline gap-2"><span className="text-2xl font-semibold tabular">{n(v.score, 2)}</span>
            <span className={cn("text-xs tabular", d !== null && d > 0 ? "text-success" : d !== null && d < 0 ? "text-destructive" : "")}>
              Δ {d === null ? "—" : `${d >= 0 ? "+" : "−"}${Math.abs(d).toFixed(3)}`}
            </span>
          </div>
          <div className="font-mono text-[10px] text-muted-foreground">{String(v.weights ?? "")}</div>
        </div>
      )
    }
    case "outcome":
      if (hideOutcome) return <div className="text-[11px] text-muted-foreground">hidden until the run finishes</div>
      return (
        <div className="space-y-0.5 text-[11px]">
          <div className="text-sm font-semibold" style={{ color: v.cancer ? KIND.cancer : undefined }}>{v.cancer ? "Lung cancer" : "No lung cancer"}</div>
          {v.cancer ? (
            <>
              <Row k="diagnosed" v={`${v.last_screen ?? ""}${typeof v.days_after_last_screen === "number" ? ` + ${v.days_after_last_screen} d` : ""}`} />
              <Row k="cancer lobe" v={String(v.cancer_lobes ?? "—")} />
              <Row k="tracked" v={`${v.tracked_lobe ?? v.tracked_side ?? "—"} ${v.lobe_match === "lobe" ? "✓ lobe" : v.lobe_match === "side" ? "✓ side" : v.lobe_match === "no" ? "✗" : ""}`} />
            </>
          ) : <Row k="track label" v={v.track_label === 0 ? "benign" : "—"} />}
          <Row k="split" v={`${v.split}${v.seen_in_training ? " ⚠ seen" : ""}`} />
        </div>
      )
  }
}

export interface PipeNodeData extends Record<string, unknown> {
  kind: NodeKind
  title: string
  st?: NodeState
  anchor?: NodeState
  hideOutcome?: boolean
  selected?: boolean
  cancer?: boolean | null
}

// theme-aware fills (light + dark), same hues as ARCH
const THEMED = {
  data: { fg: "var(--data-node)", bg: "var(--data-node-bg)" },
  frozen: { fg: "var(--frozen)", bg: "var(--frozen-bg)" },
  trained: { fg: "var(--trained)", bg: "var(--trained-bg)" },
}

export function nodeFrame(kind: NodeKind, st: NodeState | undefined, cancer?: boolean | null, hideOutcome?: boolean) {
  const pal = THEMED[PALETTE[kind]]
  const status = st?.status ?? "idle"
  let fg: string = pal.fg, bg: string = pal.bg
  if (kind === "outcome" && status === "done" && !hideOutcome) {
    fg = cancer ? KIND.cancer : CONTROL
    bg = cancer ? "color-mix(in oklch, #2a78d6 16%, var(--card))" : "var(--data-node-bg)"
  }
  return {
    status,
    style: {
      borderColor: status === "failed" ? "var(--destructive)" : fg,
      background: status === "done" ? bg : "var(--card)",
      color: status === "done" && kind !== "outcome" && PALETTE[kind] !== "data" ? fg : undefined,
      opacity: status === "idle" ? 0.55 : 1,
    },
  }
}

export function PipeNode({ data }: NodeProps) {
  const d = data as PipeNodeData
  const f = nodeFrame(d.kind, d.st, d.cancer, d.hideOutcome)
  return (
    <div
      className={cn("w-[200px] rounded-xl border-[1.5px] p-2 text-card-foreground shadow-xs transition-colors",
        f.status === "running" && "node-running", f.status === "idle" && "border-dashed", d.selected && "ring-2 ring-ring ring-offset-2 ring-offset-background")}
      style={f.style}
    >
      <Handle type="target" position={Position.Top} className="!size-1.5 !border-0 !bg-muted-foreground/50" />
      <Handle type="source" position={Position.Bottom} className="!size-1.5 !border-0 !bg-muted-foreground/50" />
      <Handle id="l" type="target" position={Position.Left} className="!size-1.5 !border-0 !bg-muted-foreground/50" />
      <Handle id="r" type="source" position={Position.Right} className="!size-1.5 !border-0 !bg-muted-foreground/50" />
      <Handle id="lt" type="source" position={Position.Left} className="!size-1.5 !border-0 !bg-transparent" />
      <Handle id="rt" type="target" position={Position.Right} className="!size-1.5 !border-0 !bg-transparent" />
      <div className="mb-1 flex items-center justify-between gap-1">
        <span className="truncate text-xs font-semibold">{d.title}</span>
        {f.status === "running" && <Loader2 className="size-3.5 animate-spin" />}
        {f.status === "failed" && <AlertCircle className="size-3.5 text-destructive" />}
      </div>
      <NodeBody kind={d.kind} st={d.st} anchor={d.anchor} hideOutcome={d.hideOutcome} />
    </div>
  )
}

export function HeaderNode({ data }: NodeProps) {
  return (
    <div className="rounded-full border border-dashed px-3 py-1 text-[11px] whitespace-nowrap text-muted-foreground" style={{ width: data.width as number }}>
      {String(data.label)}
    </div>
  )
}

export interface WalkEdgeData extends Record<string, unknown> {
  st?: NodeState
  labelY?: number
  selected?: boolean
  onSelect?: () => void
}

/** Walk-back edge, right to left between scans: match score, snapped, edge flag. */
export function WalkEdge(props: EdgeProps) {
  const { sourceX, sourceY, targetX, targetY, sourcePosition, targetPosition, markerEnd, style } = props
  const d = (props.data ?? {}) as WalkEdgeData
  const [path, lx, ly] = getBezierPath({ sourceX, sourceY, targetX, targetY, sourcePosition, targetPosition })
  const v = d.st?.values ?? {}
  return (
    <>
      <BaseEdge path={path} markerEnd={markerEnd} style={style} />
      <EdgeLabelRenderer>
        <button
          type="button"
          onClick={d.onSelect}
          className={cn("nodrag nopan pointer-events-auto absolute rounded-md border bg-card px-1.5 py-0.5 text-[10px] tabular shadow-xs",
            d.selected && "ring-2 ring-ring", d.st?.status === "running" && "node-running")}
          style={{ transform: `translate(-50%, -50%) translate(${lx}px, ${d.labelY ?? ly - 14}px)` }}
        >
          {d.st?.status === "done" ? (
            <>match {n(v.match)} · {v.snapped ? <span className="text-success">snapped</span> : "aligned"}{v.edge ? <span className="text-warning"> · edge</span> : ""}
              {typeof v.lung_shift_mm === "number" && <> · shift {n(v.lung_shift_mm, 0)} mm</>}</>
          ) : d.st?.status === "running" ? "matching…" : "walk back"}
        </button>
      </EdgeLabelRenderer>
    </>
  )
}
