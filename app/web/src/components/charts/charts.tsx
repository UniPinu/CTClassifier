// Thin lines (2 px), recessive grid, one y-axis, a legend whenever there are 2+ series,
// direct labels on the last point. Never rainbow.
import type { ReactNode } from "react"
import {
  Bar, BarChart, CartesianGrid, ComposedChart, ErrorBar, Legend, Line, LineChart, ReferenceArea, ReferenceLine,
  ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis, ZAxis, Cell, LabelList,
} from "recharts"
import { KIND } from "@/lib/colors"

const AXIS = { stroke: "var(--muted-foreground)", fontSize: 11, tickLine: false }
const GRID = <CartesianGrid stroke="var(--border)" strokeDasharray="2 4" vertical={false} />
const TIP = {
  contentStyle: { background: "var(--popover)", border: "1px solid var(--border)", borderRadius: 8, fontSize: 12 },
  labelStyle: { color: "var(--muted-foreground)" },
}

export interface Series {
  key: string
  name: string
  color: string
  dashed?: boolean
  width?: number
}

/** Per-epoch curves. data rows: { epoch, [series.key]: number }. */
export function CurveChart({ data, series, x = "epoch", height = 220, yDomain, yLabel, refLine }: {
  data: Record<string, number | null | undefined>[]
  series: Series[]
  x?: string
  height?: number
  yDomain?: [number | "auto" | "dataMin" | "dataMax", number | "auto" | "dataMin" | "dataMax"]
  yLabel?: string
  refLine?: { y: number; label: string }
}) {
  const last = (key: string) => {
    for (let i = data.length - 1; i >= 0; i--) if (data[i][key] !== null && data[i][key] !== undefined) return i
    return -1
  }
  return (
    <ResponsiveContainer width="100%" height={height}>
      <LineChart data={data} margin={{ top: 8, right: 44, bottom: 4, left: 0 }}>
        {GRID}
        <XAxis dataKey={x} {...AXIS} />
        <YAxis {...AXIS} domain={yDomain ?? ["auto", "auto"]} width={44} tickFormatter={(v) => (+v).toFixed(2)}
          label={yLabel ? { value: yLabel, angle: -90, position: "insideLeft", fontSize: 11, fill: "var(--muted-foreground)" } : undefined} />
        <Tooltip {...TIP} formatter={(v) => (typeof v === "number" ? v.toFixed(3) : String(v))} />
        {series.length > 1 && <Legend iconType="plainline" wrapperStyle={{ fontSize: 11 }} />}
        {refLine && <ReferenceLine y={refLine.y} stroke="var(--muted-foreground)" strokeDasharray="4 4"
          label={{ value: refLine.label, position: "insideTopRight", fontSize: 10, fill: "var(--muted-foreground)" }} />}
        {series.map((s) => (
          <Line key={s.key} dataKey={s.key} name={s.name} stroke={s.color} strokeWidth={s.width ?? 2} dot={false}
            strokeDasharray={s.dashed ? "4 3" : undefined} isAnimationActive={false} connectNulls>
            <LabelList dataKey={s.key} content={(p) => {
              const { index, x: lx, y: ly, value } = p as { index: number; x: number; y: number; value: number }
              if (index !== last(s.key) || value === null || value === undefined) return null
              return <text x={lx + 4} y={ly} dy={4} fontSize={10} fill={s.color}>{(+value).toFixed(3)}</text>
            }} />
          </Line>
        ))}
      </LineChart>
    </ResponsiveContainer>
  )
}

/** ROC curves in the fixed kind colours; diagonal for reference. */
export function RocChart({ curves, height = 280 }: { curves: { name: string; color: string; points: { fpr: number; tpr: number }[] }[]; height?: number }) {
  return (
    <ResponsiveContainer width="100%" height={height}>
      <LineChart margin={{ top: 8, right: 12, bottom: 16, left: 0 }}>
        <CartesianGrid stroke="var(--border)" strokeDasharray="2 4" />
        <XAxis type="number" dataKey="fpr" domain={[0, 1]} {...AXIS} tickFormatter={(v) => (+v).toFixed(1)}
          label={{ value: "1 − specificity", position: "insideBottom", offset: -8, fontSize: 11, fill: "var(--muted-foreground)" }} />
        <YAxis type="number" dataKey="tpr" domain={[0, 1]} {...AXIS} width={36} tickFormatter={(v) => (+v).toFixed(1)} />
        <Tooltip {...TIP} formatter={(v) => (typeof v === "number" ? v.toFixed(3) : String(v))} />
        <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke="var(--muted-foreground)" strokeDasharray="3 3" />
        {curves.length > 1 && <Legend iconType="plainline" wrapperStyle={{ fontSize: 11, paddingTop: 8 }} verticalAlign="top" />}
        {curves.map((c) => (
          <Line key={c.name} data={c.points} dataKey="tpr" name={c.name} stroke={c.color} strokeWidth={2} dot={false} isAnimationActive={false} />
        ))}
      </LineChart>
    </ResponsiveContainer>
  )
}

/** Histogram from pre-binned counts. bins has len(counts)+1 edges. Several series -> grouped bars. */
export function Histogram({ bins, series, height = 200, xLabel, refLines, stacked }: {
  bins: number[]
  series: { name: string; color: string; counts: number[] }[]
  height?: number
  xLabel?: string
  refLines?: { x: number; label: string }[]
  stacked?: boolean
}) {
  const data = bins.slice(0, -1).map((b, i) => ({
    x: +((b + bins[i + 1]) / 2).toFixed(3),
    label: `${b}–${bins[i + 1]}`,
    ...Object.fromEntries(series.map((s) => [s.name, s.counts[i] ?? 0])),
  }))
  return (
    <ResponsiveContainer width="100%" height={height}>
      <BarChart data={data} margin={{ top: 8, right: 8, bottom: xLabel ? 16 : 4, left: 0 }} barCategoryGap={1}>
        {GRID}
        <XAxis dataKey="x" {...AXIS} label={xLabel ? { value: xLabel, position: "insideBottom", offset: -8, fontSize: 11, fill: "var(--muted-foreground)" } : undefined} />
        <YAxis {...AXIS} width={36} allowDecimals={false} />
        <Tooltip {...TIP} labelFormatter={(_, p) => (p?.[0]?.payload as { label?: string })?.label ?? ""} />
        {series.length > 1 && <Legend wrapperStyle={{ fontSize: 11 }} />}
        {refLines?.map((r) => (
          <ReferenceLine key={r.label} x={r.x} stroke="var(--foreground)" strokeDasharray="4 3"
            label={{ value: r.label, position: "top", fontSize: 10, fill: "var(--foreground)" }} />
        ))}
        {series.map((s) => <Bar key={s.name} dataKey={s.name} fill={s.color} stackId={stacked ? "a" : undefined} isAnimationActive={false} />)}
      </BarChart>
    </ResponsiveContainer>
  )
}

/** Values with a 95% CI as whiskers. rows: { name, value, lo, hi, color? }. Horizontal bars. */
export function CiBars({ rows, height, domain, zeroLine, format = (v: number) => v.toFixed(3), hatchedWhenCrossesZero }: {
  rows: { name: string; value: number; lo: number; hi: number; color?: string }[]
  height?: number
  domain?: [number, number]
  zeroLine?: boolean
  format?: (v: number) => string
  hatchedWhenCrossesZero?: boolean
}) {
  const data = rows.map((r) => ({ ...r, err: [r.value - r.lo, r.hi - r.value], solid: !(r.lo <= 0 && r.hi >= 0) }))
  return (
    <ResponsiveContainer width="100%" height={height ?? Math.max(120, rows.length * 40 + 40)}>
      <ComposedChart data={data} layout="vertical" margin={{ top: 8, right: 56, bottom: 4, left: 8 }}>
        <defs>
          {data.map((r, i) => (
            <pattern key={i} id={`hatch-${i}`} patternUnits="userSpaceOnUse" width="6" height="6" patternTransform="rotate(45)">
              <rect width="6" height="6" fill="transparent" />
              <line x1="0" y1="0" x2="0" y2="6" stroke={r.color ?? "var(--foreground)"} strokeWidth="2.5" />
            </pattern>
          ))}
        </defs>
        <CartesianGrid stroke="var(--border)" strokeDasharray="2 4" horizontal={false} />
        <XAxis type="number" domain={domain ?? ["auto", "auto"]} {...AXIS} tickFormatter={(v) => format(+v)} />
        <YAxis type="category" dataKey="name" {...AXIS} width={110} />
        <Tooltip {...TIP} formatter={(_, __, p) => {
          const r = p.payload as { value: number; lo: number; hi: number }
          return `${format(r.value)} [${format(r.lo)}, ${format(r.hi)}]`
        }} />
        {zeroLine && <ReferenceLine x={0} stroke="var(--foreground)" />}
        <Bar dataKey="value" barSize={18} isAnimationActive={false}>
          {data.map((r, i) => (
            <Cell key={i} fill={hatchedWhenCrossesZero && !r.solid ? `url(#hatch-${i})` : r.color ?? "var(--foreground)"}
              stroke={r.color ?? "var(--foreground)"} />
          ))}
          <ErrorBar dataKey="err" width={6} strokeWidth={1.5} stroke="var(--foreground)" direction="x" />
          <LabelList dataKey="value" position="right" offset={30} fontSize={11} formatter={(v) => format(Number(v))} />
        </Bar>
      </ComposedChart>
    </ResponsiveContainer>
  )
}

/** Generic scatter. points carry { x, y, ...}; colour by group. */
export function ScatterPlot({ groups, height = 320, xLabel, yLabel, diagonal, xDomain, yDomain, onClick, tooltip, children }: {
  groups: { name: string; color: string; points: Record<string, unknown>[]; opacity?: number; size?: number }[]
  height?: number
  xLabel?: string
  yLabel?: string
  diagonal?: boolean
  xDomain?: [number, number]
  yDomain?: [number, number]
  onClick?: (p: Record<string, unknown>) => void
  tooltip?: (p: Record<string, unknown>) => ReactNode
  children?: ReactNode
}) {
  return (
    <ResponsiveContainer width="100%" height={height}>
      <ScatterChart margin={{ top: 8, right: 12, bottom: 20, left: 4 }}>
        <CartesianGrid stroke="var(--border)" strokeDasharray="2 4" />
        <XAxis type="number" dataKey="x" name={xLabel} domain={xDomain ?? ["auto", "auto"]} {...AXIS}
          tickFormatter={(v) => (+v).toFixed(1)}
          label={xLabel ? { value: xLabel, position: "insideBottom", offset: -10, fontSize: 11, fill: "var(--muted-foreground)" } : undefined} />
        <YAxis type="number" dataKey="y" name={yLabel} domain={yDomain ?? ["auto", "auto"]} {...AXIS} width={40}
          tickFormatter={(v) => (+v).toFixed(1)}
          label={yLabel ? { value: yLabel, angle: -90, position: "insideLeft", fontSize: 11, fill: "var(--muted-foreground)" } : undefined} />
        <ZAxis range={[24, 24]} />
        {diagonal && <ReferenceLine segment={[{ x: xDomain?.[0] ?? 0, y: yDomain?.[0] ?? 0 }, { x: xDomain?.[1] ?? 1, y: yDomain?.[1] ?? 1 }]}
          stroke="var(--muted-foreground)" strokeDasharray="4 4" />}
        <Tooltip {...TIP} cursor={{ strokeDasharray: "3 3" }}
          content={tooltip ? ({ payload }) => payload?.[0] ? <div className="rounded-md border bg-popover p-2 text-xs shadow-sm">{tooltip(payload[0].payload as Record<string, unknown>)}</div> : null : undefined} />
        {groups.length > 1 && <Legend wrapperStyle={{ fontSize: 11 }} verticalAlign="top" />}
        {groups.map((g) => (
          <Scatter key={g.name} name={g.name} data={g.points} fill={g.color} fillOpacity={g.opacity ?? 0.7}
            isAnimationActive={false} onClick={onClick ? (d) => onClick((d as { payload: Record<string, unknown> }).payload) : undefined}
            style={onClick ? { cursor: "pointer" } : undefined} />
        ))}
        {children}
      </ScatterChart>
    </ResponsiveContainer>
  )
}

/** A horizontal band (e.g. the expected HU range) for density plots. */
export { ReferenceArea, ReferenceLine, Line, Scatter }
export const KIND_COLORS = KIND
