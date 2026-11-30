import { Loader2 } from "lucide-react"
import type { PlanTrack } from "@/lib/types"
import { cn } from "@/lib/utils"
import { NodeBody, nodeFrame, type NodeKind } from "./nodes"
import { kindOf, titleOf } from "./NodeInspector"
import { trackNodeIds, type NodeState } from "./runState"

/** Below 900 px: the same nodes and events, one column, in reveal order. */
export function Stepper({ track, anchorYear, nodes, selected, onSelect, hideOutcome, cancer }: {
  track: PlanTrack
  anchorYear: number | null
  nodes: Record<string, NodeState>
  selected: string | null
  onSelect: (local: string) => void
  hideOutcome: boolean
  cancer: boolean | null
}) {
  const ids = trackNodeIds(track, anchorYear)
  return (
    <ol className="relative space-y-2 border-l pl-4">
      {ids.map((full) => {
        const local = full.split("/")[1]
        const st = nodes[full]
        const k = kindOf(local)
        const kind: NodeKind = k === "walk" || k === "anchor" ? "scan" : k
        const f = nodeFrame(kind, st, cancer, hideOutcome)
        return (
          <li key={full}>
            <span className={cn("absolute -left-[5px] mt-3 size-2.5 rounded-full border bg-background", st?.status === "done" && "bg-foreground")} />
            <button type="button" onClick={() => onSelect(local)}
              className={cn("w-full rounded-lg border-[1.5px] p-2 text-left", f.status === "running" && "node-running", f.status === "idle" && "border-dashed",
                selected === local && "ring-2 ring-ring")}
              style={f.style}>
              <div className="mb-1 flex items-center justify-between text-xs font-semibold">
                {titleOf(local)} {f.status === "running" && <Loader2 className="size-3.5 animate-spin" />}
              </div>
              {k === "walk" || k === "anchor" ? (
                st?.status === "done" && <div className="font-mono text-[11px]">
                  {Object.entries(st.values ?? {}).filter(([, v]) => v !== null && typeof v !== "object").slice(0, 6)
                    .map(([key, v]) => `${key} ${typeof v === "number" ? (+v).toFixed(2) : v}`).join(" · ")}
                </div>
              ) : <NodeBody kind={kind} st={st} hideOutcome={hideOutcome} />}
            </button>
          </li>
        )
      })}
    </ol>
  )
}
