// Small chart helpers for the Stage 2 page: a width hook, nice ticks, a numeric-axis histogram
// (reference lines at exact values such as the 10 / 15 mm limits) and a 100% stacked bar.
import { useState, type ReactNode } from "react"
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"
import { cn } from "@/lib/utils"
import { niceTicks, useWidth } from "./util"

export const AXIS_COLOR = "var(--muted-foreground)"
export const GRID_COLOR = "var(--border)"

/**
 * Histogram from pre-binned counts on a numeric x axis. bins has len(counts) + 1 edges.
 * refLines are drawn at exact x values. lastOpen: the last bin also holds everything above it.
 */
export function BinHist({ bins, counts, color, refLines = [], xLabel, height = 200, unit = "", lastOpen, digits = 1 }: {
  bins: number[]
  counts: number[]
  color: string
  refLines?: { x: number; label: string; dashed?: boolean }[]
  xLabel?: string
  height?: number
  unit?: string
  lastOpen?: boolean
  digits?: number
}) {
  const [ref, w] = useWidth()
  const [hover, setHover] = useState<number | null>(null)
  const m = { l: 36, r: 10, t: 22, b: xLabel ? 34 : 20 }
  const iw = Math.max(0, w - m.l - m.r)
  const ih = height - m.t - m.b
  const x0 = bins[0], x1 = bins[bins.length - 1]
  const max = Math.max(1, ...counts)
  const sx = (v: number) => m.l + ((v - x0) / (x1 - x0)) * iw
  const sy = (v: number) => m.t + ih - (v / max) * ih
  const yt = niceTicks(0, max, 4).filter((t) => Number.isInteger(t))
  const xt = niceTicks(x0, x1, Math.max(2, Math.min(8, Math.floor(iw / 50))))
  const fmt = (v: number) => (Number.isInteger(v) ? String(v) : v.toFixed(digits))
  const binLabel = (i: number) =>
    lastOpen && i === counts.length - 1 ? `≥ ${fmt(bins[i])}${unit}` : `${fmt(bins[i])}–${fmt(bins[i + 1])}${unit}`
  return (
    <div ref={ref} className="relative w-full" style={{ height }}>
      {w > 0 && (
        <svg width={w} height={height} className="overflow-visible" role="img">
          {yt.map((t) => (
            <g key={t}>
              <line x1={m.l} x2={m.l + iw} y1={sy(t)} y2={sy(t)} stroke={GRID_COLOR} strokeDasharray="2 4" />
              <text x={m.l - 6} y={sy(t)} dy={4} textAnchor="end" fontSize={11} fill={AXIS_COLOR}>{t}</text>
            </g>
          ))}
          {counts.map((c, i) => {
            const xa = sx(bins[i]) + 0.5, xb = sx(bins[i + 1]) - 0.5
            return (
              <rect key={i} x={xa} width={Math.max(0.5, xb - xa)} y={sy(c)} height={m.t + ih - sy(c)} fill={color}
                fillOpacity={hover === null || hover === i ? 0.85 : 0.5}
                onMouseEnter={() => setHover(i)} onMouseLeave={() => setHover(null)} />
            )
          })}
          {/* transparent hit areas so empty bins also show their tooltip */}
          {counts.map((_, i) => (
            <rect key={`h${i}`} x={sx(bins[i])} width={sx(bins[i + 1]) - sx(bins[i])} y={m.t} height={ih} fill="transparent"
              onMouseEnter={() => setHover(i)} onMouseLeave={() => setHover(null)} />
          ))}
          <line x1={m.l} x2={m.l + iw} y1={m.t + ih} y2={m.t + ih} stroke={AXIS_COLOR} strokeOpacity={0.5} />
          {xt.map((t) => (
            <text key={t} x={sx(t)} y={m.t + ih + 14} textAnchor="middle" fontSize={11} fill={AXIS_COLOR}>{fmt(t)}</text>
          ))}
          {xLabel && <text x={m.l + iw / 2} y={height - 4} textAnchor="middle" fontSize={11} fill={AXIS_COLOR}>{xLabel}</text>}
          {refLines.map((r, i) => (
            <g key={r.label} pointerEvents="none">
              <line x1={sx(r.x)} x2={sx(r.x)} y1={m.t - 4} y2={m.t + ih} stroke="var(--foreground)" strokeWidth={r.dashed ? 1 : 2}
                strokeDasharray={r.dashed ? "4 3" : undefined} />
              <text x={sx(r.x) + 3} y={m.t - 8 + (i % 2) * 11} fontSize={10} fill="var(--foreground)">{r.label}</text>
            </g>
          ))}
        </svg>
      )}
      {hover !== null && w > 0 && (
        <div className="pointer-events-none absolute z-10 rounded-md border bg-popover px-2 py-1 text-xs shadow-sm"
          style={{ left: Math.min(w - 120, Math.max(0, sx(bins[hover]))), top: 0 }}>
          <span className="text-muted-foreground">{binLabel(hover)}</span> · <b className="tabular">{counts[hover]}</b>
        </div>
      )}
    </div>
  )
}

/** One 100% bar split into segments, with counts. */
export function StackBar({ segments, className }: { segments: { name: string; value: number; color: string; opacity?: number }[]; className?: string }) {
  const total = segments.reduce((s, x) => s + x.value, 0)
  return (
    <div className={cn("flex h-5 w-full overflow-hidden rounded-md bg-muted", className)}>
      {total > 0 && segments.map((s) => (
        <div key={s.name} title={`${s.name}: ${s.value} (${((100 * s.value) / total).toFixed(0)}%)`}
          className="flex items-center justify-center overflow-hidden text-[10px] font-medium whitespace-nowrap text-white"
          style={{ width: `${(100 * s.value) / total}%`, background: s.color, opacity: s.opacity ?? 1 }}>
          {s.value / total > 0.12 && `${((100 * s.value) / total).toFixed(0)}%`}
        </div>
      ))}
    </div>
  )
}

/** Inline legend entries. */
export function Legend({ items, className }: { items: { name: ReactNode; color: string; shape?: "dot" | "line" | "hatch"; opacity?: number }[]; className?: string }) {
  return (
    <div className={cn("flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-muted-foreground", className)}>
      {items.map((it, i) => (
        <span key={i} className="inline-flex items-center gap-1.5">
          {it.shape === "line" ? (
            <span className="inline-block h-0.5 w-4 rounded" style={{ background: it.color, opacity: it.opacity }} />
          ) : it.shape === "hatch" ? (
            <span className="inline-block size-3 rounded-sm border" style={{
              borderColor: it.color,
              background: `repeating-linear-gradient(45deg, ${it.color} 0 2px, transparent 2px 5px)`,
            }} />
          ) : (
            <span className="inline-block size-2.5 rounded-full" style={{ background: it.color, opacity: it.opacity }} />
          )}
          {it.name}
        </span>
      ))}
    </div>
  )
}

/** A compact single-choice segmented control. */
export function Choice<T extends string>({ value, onChange, options, label }: {
  value: T
  onChange: (v: T) => void
  options: { value: T; label: ReactNode }[]
  label?: string
}) {
  return (
    <div className="flex flex-wrap items-center gap-2">
      {label && <span className="text-xs text-muted-foreground">{label}</span>}
      <ToggleGroup type="single" variant="outline" size="sm" spacing={0} value={value}
        onValueChange={(v) => v && onChange(v as T)}>
        {options.map((o) => (
          <ToggleGroupItem key={o.value} value={o.value} className="px-2.5 text-xs">{o.label}</ToggleGroupItem>
        ))}
      </ToggleGroup>
    </div>
  )
}
