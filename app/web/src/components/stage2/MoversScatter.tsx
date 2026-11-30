// Stage 1 score (x) vs tracker score (y) per validation window, with the diagonal.
// Above the diagonal: the tracker ranks the window higher than Stage 1 alone.
import { useMemo, useState } from "react"
import { ScatterPlot } from "@/components/charts/charts"
import { Switch } from "@/components/ui/switch"
import { CONTROL, KIND } from "@/lib/colors"
import { score } from "@/lib/format"
import type { MoverPoint } from "@/lib/types"
import { logit } from "./util"

export function MoversScatter({ points, onOpen, height = 340 }: { points: MoverPoint[]; onOpen?: (pid: number) => void; height?: number }) {
  const [useLogit, setUseLogit] = useState(true)
  const { groups, dom } = useMemo(() => {
    const tf = (v: number) => (useLogit ? logit(v) : v)
    const mk = (label: number) => points.filter((p) => p.label === label).map((p) => ({ ...p, x: tf(p.stage1), y: tf(p.tracker) }))
    const all = points.flatMap((p) => [tf(p.stage1), tf(p.tracker)])
    const dom: [number, number] = useLogit && all.length
      ? [Math.floor(Math.min(...all)), Math.ceil(Math.max(...all))]
      : [0, 1]
    return {
      dom,
      groups: [
        { name: "benign", color: CONTROL, points: mk(0), opacity: 0.45 },
        { name: "cancer", color: KIND.cancer, points: mk(1), opacity: 0.85 },
      ],
    }
  }, [points, useLogit])
  const up = points.filter((p) => p.tracker > p.stage1)
  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-muted-foreground">
        <span>
          cancers above the diagonal: {up.filter((p) => p.label === 1).length} / {points.filter((p) => p.label === 1).length} ·
          benign below: {points.filter((p) => p.label === 0 && p.tracker < p.stage1).length} / {points.filter((p) => p.label === 0).length}
        </span>
        <label className="flex items-center gap-2"><Switch size="sm" checked={useLogit} onCheckedChange={setUseLogit} /> logit axes</label>
      </div>
      <ScatterPlot
        groups={groups}
        height={height}
        diagonal
        xDomain={dom}
        yDomain={dom}
        xLabel={useLogit ? "Stage 1 score (logit)" : "Stage 1 score"}
        yLabel={useLogit ? "tracker score (logit)" : "tracker score"}
        onClick={onOpen ? (p) => onOpen(Number(p.pid)) : undefined}
        tooltip={(p) => {
          const m = p as unknown as MoverPoint
          return (
            <div className="space-y-0.5">
              <div className="font-medium">{m.track_id} · pid {m.pid}</div>
              <div className="text-muted-foreground">{m.label === 1 ? "cancer" : "benign"} · anchor T{m.anchor_yr}</div>
              <div className="tabular">Stage 1 score {score(m.stage1)} · tracker {score(m.tracker)} · trend {score(m.trend)}</div>
            </div>
          )
        }}
      />
    </div>
  )
}
