// Embedding explorer: x = Stage 1 logit (the cancer direction), y = PC1 of the frozen embeddings.
// Points are the newest cube of every track; up to 30 tracks are drawn as paths, oldest -> newest with arrows.
import { useId, useMemo, useState } from "react"
import { CONTROL, KIND } from "@/lib/colors"
import type { ExplorerData } from "@/lib/types"
import { AXIS_COLOR, GRID_COLOR, Legend } from "./shared"
import { niceTicks, useWidth } from "./util"

type Hover = { px: number; py: number; pid: number; yr: number; track_id: string; label: number; split?: string; path?: boolean }

const pad = (lo: number, hi: number, f = 0.04) => {
  const d = (hi - lo) * f || 1
  return [lo - d, hi + d] as const
}

/** Robust range: 0.5% – 99.5% quantiles, so a few extreme logits do not squash the plot. */
function range(vals: number[]) {
  const s = [...vals].sort((a, b) => a - b)
  if (!s.length) return [0, 1] as const
  const q = (p: number) => s[Math.min(s.length - 1, Math.max(0, Math.round(p * (s.length - 1))))]
  return pad(q(0.005), q(0.995))
}

export function EmbeddingScatter({ data, height = 420, onOpen, showPaths = true }: {
  data: ExplorerData
  height?: number
  onOpen?: (pid: number) => void
  showPaths?: boolean
}) {
  const uid = useId().replace(/:/g, "")
  const [ref, w] = useWidth()
  const [hover, setHover] = useState<Hover | null>(null)
  const m = { l: 44, r: 12, t: 10, b: 38 }
  const iw = Math.max(0, w - m.l - m.r)
  const ih = height - m.t - m.b

  const { xd, yd } = useMemo(() => {
    const xs = [...data.points.map((p) => p.x), ...data.paths.flatMap((p) => p.points.map((q) => q.x))]
    const ys = [...data.points.map((p) => p.y), ...data.paths.flatMap((p) => p.points.map((q) => q.y))]
    return { xd: range(xs), yd: range(ys) }
  }, [data])
  const sx = (v: number) => m.l + ((Math.min(xd[1], Math.max(xd[0], v)) - xd[0]) / (xd[1] - xd[0])) * iw
  const sy = (v: number) => m.t + ih - ((Math.min(yd[1], Math.max(yd[0], v)) - yd[0]) / (yd[1] - yd[0])) * ih
  const xt = niceTicks(xd[0], xd[1], Math.max(3, Math.min(10, Math.floor(iw / 60))))
  const yt = niceTicks(yd[0], yd[1], 6)

  // benign first so cancers are drawn on top
  const pts = useMemo(() => [...data.points].sort((a, b) => a.label - b.label), [data.points])
  const color = (label: number) => (label === 1 ? KIND.cancer : CONTROL)
  const fade = showPaths && data.paths.length > 0

  return (
    <div className="space-y-2">
      <Legend items={[
        { name: "cancer track (newest cube)", color: KIND.cancer },
        { name: "benign track (newest cube)", color: CONTROL },
        ...(fade ? [{ name: "track path, oldest → newest", color: "var(--foreground)", shape: "line" as const }] : []),
      ]} />
      <div ref={ref} className="relative w-full" style={{ height }} onMouseLeave={() => setHover(null)}>
        {w > 0 && (
          <svg width={w} height={height} role="img" aria-label="Embedding explorer">
            <defs>
              {[0, 1].map((l) => (
                <marker key={l} id={`${uid}-arrow-${l}`} viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7"
                  orient="auto-start-reverse" markerUnits="userSpaceOnUse">
                  <path d="M0,0 L10,5 L0,10 z" fill={color(l)} />
                </marker>
              ))}
            </defs>
            {xt.map((t) => <line key={`gx${t}`} x1={sx(t)} x2={sx(t)} y1={m.t} y2={m.t + ih} stroke={GRID_COLOR} strokeDasharray="2 4" />)}
            {yt.map((t) => <line key={`gy${t}`} x1={m.l} x2={m.l + iw} y1={sy(t)} y2={sy(t)} stroke={GRID_COLOR} strokeDasharray="2 4" />)}
            {xd[0] < 0 && xd[1] > 0 && (
              <line x1={sx(0)} x2={sx(0)} y1={m.t} y2={m.t + ih} stroke={AXIS_COLOR} strokeOpacity={0.6} strokeDasharray="4 4" />
            )}
            {xt.map((t) => <text key={`tx${t}`} x={sx(t)} y={m.t + ih + 14} textAnchor="middle" fontSize={11} fill={AXIS_COLOR}>{t}</text>)}
            {yt.map((t) => <text key={`ty${t}`} x={m.l - 6} y={sy(t)} dy={4} textAnchor="end" fontSize={11} fill={AXIS_COLOR}>{t}</text>)}
            <text x={m.l + iw / 2} y={height - 4} textAnchor="middle" fontSize={11} fill={AXIS_COLOR}>Stage 1 logit (cancer direction) →</text>
            <text transform={`translate(11 ${m.t + ih / 2}) rotate(-90)`} textAnchor="middle" fontSize={11} fill={AXIS_COLOR}>PC1 of embeddings</text>

            <g>
              {pts.map((p) => (
                <circle key={p.track_id} cx={sx(p.x)} cy={sy(p.y)} r={p.label === 1 ? 3 : 2.4} fill={color(p.label)}
                  fillOpacity={fade ? (p.label === 1 ? 0.45 : 0.22) : p.label === 1 ? 0.8 : 0.4}
                  style={{ cursor: onOpen ? "pointer" : undefined }}
                  onMouseEnter={() => setHover({ px: sx(p.x), py: sy(p.y), pid: p.pid, yr: p.yr, track_id: p.track_id, label: p.label, split: p.split })}
                  onClick={() => onOpen?.(p.pid)} />
              ))}
            </g>

            {fade && data.paths.map((path) => {
              const c = color(path.label)
              return (
                <g key={path.track_id}>
                  {path.points.slice(1).map((q, i) => {
                    const a = path.points[i]
                    // stop the segment a bit short so the arrowhead sits next to the point, not on it
                    const x1 = sx(a.x), y1 = sy(a.y), x2 = sx(q.x), y2 = sy(q.y)
                    const len = Math.hypot(x2 - x1, y2 - y1) || 1
                    const k = Math.max(0, (len - 4) / len)
                    return (
                      <line key={i} x1={x1} y1={y1} x2={x1 + (x2 - x1) * k} y2={y1 + (y2 - y1) * k} stroke={c} strokeWidth={2}
                        strokeOpacity={0.9} markerEnd={len > 8 ? `url(#${uid}-arrow-${path.label})` : undefined} />
                    )
                  })}
                  {path.points.map((q, i) => (
                    <circle key={i} cx={sx(q.x)} cy={sy(q.y)} r={i === path.points.length - 1 ? 4 : 3}
                      fill={i === path.points.length - 1 ? c : "var(--card)"} stroke={c} strokeWidth={1.5}
                      style={{ cursor: onOpen ? "pointer" : undefined }}
                      onMouseEnter={() => setHover({ px: sx(q.x), py: sy(q.y), pid: path.pid, yr: q.yr, track_id: path.track_id, label: path.label, path: true })}
                      onClick={() => onOpen?.(path.pid)} />
                  ))}
                </g>
              )
            })}
            {hover && <circle cx={hover.px} cy={hover.py} r={6} fill="none" stroke="var(--foreground)" strokeWidth={1.5} pointerEvents="none" />}
          </svg>
        )}
        {hover && (
          <div className="pointer-events-none absolute z-10 rounded-md border bg-popover px-2 py-1 text-xs shadow-sm"
            style={{ left: Math.min(Math.max(0, w - 170), hover.px + 10), top: Math.max(0, hover.py - 44) }}>
            <div className="font-medium">pid {hover.pid} · T{hover.yr}</div>
            <div className="text-muted-foreground">
              {hover.track_id} · {hover.label === 1 ? "cancer" : "benign"}{hover.split ? ` · ${hover.split}` : ""}{hover.path ? " · path" : ""}
            </div>
          </div>
        )}
      </div>
    </div>
  )
}
