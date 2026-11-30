// Per-anchor-year small multiples: one panel per anchor year (T1, T2, …), one row per setting,
// Stage 1 AUC (purple) and tracker AUC (teal) joined by a line. stage2_results.csv stores no CI per year.
import { SERIES } from "@/lib/colors"
import { auc } from "@/lib/format"
import type { Stage2Result } from "@/lib/types"
import { AXIS_COLOR, GRID_COLOR, Legend } from "./shared"
import { niceTicks, useWidth } from "./util"

export function AnchorMultiples({ rows }: { rows: Stage2Result[] }) {
  const years = Array.from(new Set(rows.flatMap((r) => Object.keys(r.by_anchor ?? {})))).sort()
  const vals = rows.flatMap((r) => Object.values(r.by_anchor ?? {}).flatMap((v) => [v.stage1, v.tracker])).filter(Number.isFinite)
  const lo = vals.length ? Math.max(0, Math.floor((Math.min(...vals) - 0.01) * 50) / 50) : 0.5
  if (!years.length) return <p className="text-sm text-muted-foreground">No per-anchor-year numbers in stage2_results.csv.</p>
  return (
    <div className="space-y-2">
      <Legend items={[{ name: "Stage 1", color: SERIES.stage1 }, { name: "tracker", color: SERIES.tracker }]} />
      <div className="grid gap-4 md:grid-cols-2">
        {years.map((y) => (
          <div key={y} className="min-w-0 rounded-lg border p-3">
            <div className="mb-1 text-sm font-medium">Anchor {y}</div>
            <Panel rows={rows} year={y} domain={[lo, 1]} />
          </div>
        ))}
      </div>
    </div>
  )
}

function Panel({ rows, year, domain }: { rows: Stage2Result[]; year: string; domain: [number, number] }) {
  const [ref, w] = useWidth()
  const items = rows.filter((r) => r.by_anchor?.[year])
  const rowH = 30
  const m = { l: 76, r: 12, t: 6, b: 22 }
  const h = m.t + m.b + Math.max(1, items.length) * rowH
  const iw = Math.max(0, w - m.l - m.r)
  const sx = (v: number) => m.l + ((v - domain[0]) / (domain[1] - domain[0])) * iw
  const ticks = niceTicks(domain[0], domain[1], Math.max(2, Math.min(5, Math.floor(iw / 60))))
  return (
    <div ref={ref} className="w-full" style={{ height: h }}>
      {w > 0 && (
        <svg width={w} height={h}>
          {ticks.map((t) => (
            <g key={t}>
              <line x1={sx(t)} x2={sx(t)} y1={m.t} y2={h - m.b} stroke={GRID_COLOR} strokeDasharray="2 4" />
              <text x={sx(t)} y={h - 6} textAnchor="middle" fontSize={10} fill={AXIS_COLOR}>{t.toFixed(2)}</text>
            </g>
          ))}
          {items.length === 0 && <text x={m.l} y={m.t + 18} fontSize={11} fill={AXIS_COLOR}>no windows</text>}
          {items.map((r, i) => {
            const v = r.by_anchor[year]
            const cy = m.t + i * rowH + rowH / 2
            const label = `${r.setting}${r.split === "test" ? " (test)" : ""}`
            return (
              <g key={`${r.setting}-${r.split}-${r.time}`}>
                <title>{`${label} · ${year}: Stage 1 ${auc(v.stage1)}, tracker ${auc(v.tracker)} · ${v.n} windows, ${v.n_cancer} cancers`}</title>
                <text x={m.l - 8} y={cy} dy={4} textAnchor="end" fontSize={11} fill="var(--foreground)">{label}</text>
                <text x={m.l - 8} y={cy} dy={14} textAnchor="end" fontSize={9} fill={AXIS_COLOR}>{v.n_cancer} c / {v.n}</text>
                <line x1={sx(v.stage1)} x2={sx(v.tracker)} y1={cy} y2={cy} stroke={AXIS_COLOR} strokeWidth={2} strokeOpacity={0.6} />
                <circle cx={sx(v.stage1)} cy={cy} r={4.5} fill={SERIES.stage1} />
                <circle cx={sx(v.tracker)} cy={cy} r={4.5} fill={SERIES.tracker} />
              </g>
            )
          })}
        </svg>
      )}
    </div>
  )
}
