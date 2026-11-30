// Tracker − Stage 1 AUC per setting, 95% CI whiskers, vertical line at 0.
// Solid bar when the CI excludes 0, hatched otherwise.
import { CiBars } from "@/components/charts/charts"
import { SERIES } from "@/lib/colors"
import { signed } from "@/lib/format"
import type { Stage2Result } from "@/lib/types"
import { Legend } from "./shared"

export function DeltaChart({ rows }: { rows: Stage2Result[] }) {
  const data = rows.map((r) => ({
    name: `${r.setting}${r.split === "test" ? " (test)" : ""}`,
    value: r.auc_diff, lo: r.auc_diff_lo, hi: r.auc_diff_hi, color: SERIES.tracker,
  }))
  const ext = Math.max(0.02, ...data.flatMap((d) => [Math.abs(d.lo), Math.abs(d.hi)]))
  const lim = Math.ceil(ext * 1.15 * 100) / 100
  return (
    <div className="space-y-2">
      <Legend items={[
        { name: "CI excludes 0", color: SERIES.tracker },
        { name: "CI includes 0", color: SERIES.tracker, shape: "hatch" },
      ]} />
      <CiBars rows={data} domain={[-lim, lim]} zeroLine hatchedWhenCrossesZero format={(v) => signed(v)} />
    </div>
  )
}
