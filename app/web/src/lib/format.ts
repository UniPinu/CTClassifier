export const auc = (v: number | null | undefined) => (v === null || v === undefined || Number.isNaN(v) ? "—" : v.toFixed(3))
export const ci = (lo?: number | null, hi?: number | null) =>
  lo === null || lo === undefined || hi === null || hi === undefined ? "" : `[${lo.toFixed(3)}, ${hi.toFixed(3)}]`
export const signed = (v: number | null | undefined, d = 3) =>
  v === null || v === undefined ? "—" : `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(d)}`
export const pct = (v: number | null | undefined, d = 0) => (v === null || v === undefined ? "—" : `${(v * 100).toFixed(d)}%`)
export const num = (v: number | null | undefined, d = 0) =>
  v === null || v === undefined || Number.isNaN(v) ? "—" : v.toLocaleString("en-US", { maximumFractionDigits: d, minimumFractionDigits: d })
export const score = (v: number | null | undefined) => (v === null || v === undefined ? "—" : v.toFixed(2))

export function duration(seconds: number | null | undefined) {
  if (seconds === null || seconds === undefined) return "—"
  if (seconds < 60) return `${Math.round(seconds)} s`
  if (seconds < 3600) return `${Math.floor(seconds / 60)} min ${Math.round(seconds % 60)} s`
  return `${Math.floor(seconds / 3600)} h ${Math.round((seconds % 3600) / 60)} min`
}

export const years = (s: string) => (s ? s.split(" ").filter(Boolean) : [])
