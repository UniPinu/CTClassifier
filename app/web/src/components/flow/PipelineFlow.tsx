import { Background, Controls, MarkerType, ReactFlow, type Edge, type Node } from "@xyflow/react"
import "@xyflow/react/dist/style.css"
import { useEffect, useMemo, useState } from "react"
import type { PlanTrack } from "@/lib/types"
import { HeaderNode, PipeNode, WalkEdge, type NodeKind, type PipeNodeData } from "./nodes"
import type { NodeState } from "./runState"

const COL = 250
const Y = { header: 0, scan: 64, cube: 270, enc: 390, emb: 465, gru: 590, score: 715, outcome: 850 }
const nodeTypes = { pipe: PipeNode, header: HeaderNode }
const edgeTypes = { walk: WalkEdge }

export const TITLES: Record<NodeKind, string> = {
  scan: "Scan", cube: "Cube 72³ mm", enc: "Encoder", emb: "Embedding · 128", gru: "GRU", stage1: "Stage 1 score", tracker: "Tracker score", outcome: "Outcome",
}

function useDark() {
  const [dark, setDark] = useState(() => document.documentElement.classList.contains("dark"))
  useEffect(() => {
    const o = new MutationObserver(() => setDark(document.documentElement.classList.contains("dark")))
    o.observe(document.documentElement, { attributes: true, attributeFilter: ["class"] })
    return () => o.disconnect()
  }, [])
  return dark
}

export function PipelineFlow({ track, anchorYear, nodes, selected, onSelect, hideOutcome, cancer }: {
  track: PlanTrack
  anchorYear: number | null
  nodes: Record<string, NodeState>
  selected: string | null // local id, e.g. "scan:T2"
  onSelect: (localId: string) => void
  hideOutcome: boolean
  cancer: boolean | null
}) {
  const dark = useDark()
  const p = track.id
  const years = track.screenings
  const window = years.slice(-3)
  const newest = anchorYear !== null && years.includes(anchorYear) ? anchorYear : years[years.length - 1]
  const get = (local: string) => nodes[`${p}/${local}`]

  const { rfNodes, rfEdges } = useMemo(() => {
    const xs = new Map(years.map((y, i) => [y, i * COL]))
    const last = xs.get(newest) ?? 0
    const rfNodes: Node[] = []
    const add = (local: string, kind: NodeKind, title: string, x: number, y: number, extra: Partial<PipeNodeData> = {}) =>
      rfNodes.push({
        id: local, type: "pipe", position: { x, y }, draggable: false,
        data: { kind, title, st: get(local), selected: selected === local, hideOutcome, cancer, ...extra } satisfies PipeNodeData,
      })
    rfNodes.push({ id: "hdr", type: "header", position: { x: 0, y: Y.header }, selectable: false, draggable: false,
      data: { label: "Walk back, newest → oldest: lung shift → match anatomy → snap", width: Math.max(200, last + 200) } })
    for (const y of years) {
      const x = xs.get(y)!
      add(`scan:T${y}`, "scan", `Scan T${y}`, x, Y.scan, y === newest ? { anchor: get("anchor") } : {})
      add(`cube:T${y}`, "cube", `Cube T${y}`, x, Y.cube)
      add(`enc:T${y}`, "enc", `Encoder T${y} ❄`, x, Y.enc)
      add(`emb:T${y}`, "emb", `Embedding T${y}`, x, Y.emb)
      if (window.includes(y)) add(`gru:T${y}`, "gru", `GRU h${window.indexOf(y)}`, x, Y.gru)
    }
    const s1x = years.length > 1 ? last - COL : last - COL / 2
    add("stage1", "stage1", "Stage 1 score", s1x, Y.score)
    add("tracker", "tracker", "Tracker score", last, Y.score)
    add("outcome", "outcome", "Outcome", (s1x + last) / 2, Y.outcome)

    const status = (local: string) => get(local)?.status
    const edge = (id: string, source: string, target: string, opts: Partial<Edge> = {}): Edge => {
      const st = status(target)
      const done = st === "done"
      return {
        id, source, target, animated: st === "running",
        style: { stroke: done ? "var(--foreground)" : "var(--muted-foreground)", strokeWidth: done ? 1.5 : 1, opacity: st ? 1 : 0.45 },
        markerEnd: { type: MarkerType.ArrowClosed, width: 14, height: 14, color: done ? "var(--foreground)" : "var(--muted-foreground)" },
        ...opts,
      }
    }
    const rfEdges: Edge[] = []
    const desc = [...years].reverse()
    desc.slice(1).forEach((y, i) => {
      const newer = desc[i]
      const wid = `walk:T${newer}->T${y}`
      const st = get(wid)
      rfEdges.push({
        ...edge(wid, `scan:T${newer}`, `scan:T${y}`, { type: "walk", sourceHandle: "lt", targetHandle: "rt" }),
        animated: st?.status === "running",
        style: { stroke: st?.status === "done" ? "var(--foreground)" : "var(--muted-foreground)", strokeWidth: 1.5, opacity: st ? 1 : 0.45 },
        data: { st, selected: selected === wid, onSelect: () => onSelect(wid), labelY: Y.scan - 14 },
      })
    })
    for (const y of years) {
      rfEdges.push(edge(`e-sc-${y}`, `scan:T${y}`, `cube:T${y}`))
      rfEdges.push(edge(`e-ce-${y}`, `cube:T${y}`, `enc:T${y}`))
      rfEdges.push(edge(`e-ee-${y}`, `enc:T${y}`, `emb:T${y}`))
      if (window.includes(y)) rfEdges.push(edge(`e-eg-${y}`, `emb:T${y}`, `gru:T${y}`))
    }
    window.slice(1).forEach((y, i) => rfEdges.push(edge(`e-gg-${y}`, `gru:T${window[i]}`, `gru:T${y}`, { sourceHandle: "r", targetHandle: "l" })))
    rfEdges.push(edge("e-gt", `gru:T${window[window.length - 1]}`, "tracker"))
    rfEdges.push(edge("e-s1", `emb:T${newest}`, "stage1", { style: { strokeDasharray: "5 4", stroke: "var(--muted-foreground)" }, type: "smoothstep" }))
    rfEdges.push(edge("e-o1", "stage1", "outcome", { style: { strokeDasharray: "2 3", stroke: "var(--muted-foreground)", opacity: 0.5 } }))
    rfEdges.push(edge("e-o2", "tracker", "outcome", { style: { strokeDasharray: "2 3", stroke: "var(--muted-foreground)", opacity: 0.5 } }))
    return { rfNodes, rfEdges }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [track, anchorYear, nodes, selected, hideOutcome, cancer])

  return (
    <div className="h-[min(78vh,980px)] min-h-[560px] w-full overflow-hidden rounded-xl border bg-background">
      <ReactFlow
        nodes={rfNodes}
        edges={rfEdges}
        nodeTypes={nodeTypes}
        edgeTypes={edgeTypes}
        colorMode={dark ? "dark" : "light"}
        fitView
        fitViewOptions={{ padding: 0.08 }}
        minZoom={0.3}
        maxZoom={2}
        nodesConnectable={false}
        elementsSelectable
        onNodeClick={(_, node) => node.id !== "hdr" && onSelect(node.id)}
        onEdgeClick={(_, e) => e.id.startsWith("walk:") && onSelect(e.id)}
        proOptions={{ hideAttribution: true }}
      >
        <Background gap={16} size={1} />
        <Controls showInteractive={false} />
      </ReactFlow>
    </div>
  )
}
