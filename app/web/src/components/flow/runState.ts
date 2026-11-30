import type { NodeStatus, NodeValues, Outcome, PlanTrack, RegistryRow, RunEvent } from "@/lib/types"

export interface NodeState {
  status: NodeStatus
  values?: NodeValues
  images?: Record<string, string>
  vector?: number[]
  z?: number[]
  r?: number[]
  per_year?: { yr: number; score: number }[]
  details?: Outcome
  error?: string
}

export interface LogEntry {
  t: string
  type: RunEvent["type"]
  node?: string // full id incl. track prefix
  text: string
  level: "info" | "notice" | "error"
}

export interface RunState {
  runId: string | null
  pid: number | null
  mode: "cached" | "live" | null
  locate: "records" | "boxes" | null
  registry: RegistryRow | null
  screenings: number[]
  anchorYear: number | null
  tracks: PlanTrack[]
  selected: string | null // track id "t0"
  nodes: Record<string, NodeState> // key: "t0/scan:T2"
  order: string[] // node ids in the order they first reached done (for the stepper)
  log: LogEntry[]
  running: boolean
  seconds: number | null
  error: string | null
}

export const initialRun: RunState = {
  runId: null, pid: null, mode: null, locate: null, registry: null, screenings: [], anchorYear: null, tracks: [],
  selected: null, nodes: {}, order: [], log: [], running: false, seconds: null, error: null,
}

const now = () => new Date().toLocaleTimeString("en-GB", { hour12: false })

export function describe(id: string, st: NodeState): string {
  const local = id.split("/")[1] ?? id
  const v = st.values ?? {}
  const f = (k: string, d = 2) => (typeof v[k] === "number" ? (v[k] as number).toFixed(d) : v[k] ?? "—")
  if (st.status === "running") return `${local} …`
  if (st.status === "failed") return `${local} failed${v.error ? `: ${v.error}` : ""}`
  if (local.startsWith("scan:")) return `${local} ↓ ${v.slices ?? "?"} slices, ${f("thickness_mm", 1)} mm${v.seconds !== undefined ? `, ${v.seconds} s` : v.cached ? " (cached)" : ""}`
  if (local === "anchor") return `anchor: ${v.source ?? ""} at (${v.z}, ${v.y}, ${v.x})`
  if (local.startsWith("walk:")) return `${local}: match ${f("match")}, ${v.snapped ? `snapped (${f("nearest_mm", 1)} mm)` : "aligned"}${v.edge ? ", edge!" : ""}`
  if (local.startsWith("cube:")) return `${local} cropped at (${v.z}, ${v.y}, ${v.x}), ${f("hu_centre", 0)} HU`
  if (local.startsWith("enc:")) return `${local}: ${f("ms", 0)} ms`
  if (local.startsWith("emb:")) return `${local}: Stage 1 score ${f("score", 3)}`
  if (local.startsWith("gru:")) return `${local}: z̄ ${f("z_mean")}, r̄ ${f("r_mean")}`
  if (local === "stage1") return `Stage 1 score ${f("score", 3)}`
  if (local === "tracker") return `Tracker score ${f("score", 3)} (Δ ${typeof v.delta === "number" ? (v.delta >= 0 ? "+" : "") + v.delta.toFixed(3) : "—"})`
  if (local === "outcome") return `Outcome: ${v.cancer ? "cancer" : "no cancer"}`
  return local
}

export function reduce(s: RunState, e: RunEvent | { type: "reset" } | { type: "ended" } | { type: "select"; track: string }): RunState {
  switch (e.type) {
    case "reset":
      return { ...initialRun, running: true }
    case "ended":
      return { ...s, running: false }
    case "select":
      return { ...s, selected: e.track }
    case "started":
      return { ...s, runId: e.run_id, pid: e.pid, mode: e.mode, locate: e.locate, running: true,
        log: [...s.log, { t: now(), type: e.type, text: `run ${e.run_id} (${e.mode}, lesions from ${e.locate})`, level: "info" }] }
    case "patient":
      return { ...s, registry: e.registry }
    case "plan":
      return {
        ...s, screenings: e.screenings, anchorYear: e.anchor_year, tracks: e.tracks,
        selected: s.selected && e.tracks.some((t) => t.id === s.selected) && !e.provisional ? s.selected : e.selected,
        log: [...s.log, { t: now(), type: e.type, level: "info",
          text: `plan: ${e.screenings.map((y) => `T${y}`).join(" ")}, anchor T${e.anchor_year}, ${e.tracks.length} track(s)${e.provisional ? " (provisional)" : ""}` }],
      }
    case "node": {
      const prev = s.nodes[e.id]
      const st: NodeState = {
        ...prev, status: e.status, values: e.values ?? prev?.values, images: e.images ?? prev?.images,
        vector: e.vector ?? prev?.vector, z: e.z ?? prev?.z, r: e.r ?? prev?.r, per_year: e.per_year ?? prev?.per_year,
        details: e.details ?? prev?.details,
      }
      const order = e.status !== "running" && !s.order.includes(e.id) ? [...s.order, e.id] : s.order
      const quiet = e.status === "running" && (e.id.includes("/enc:") || e.id.includes("/emb:") || e.id.includes("/gru:"))
      return {
        ...s, nodes: { ...s.nodes, [e.id]: st }, order,
        log: quiet ? s.log : [...s.log, { t: now(), type: e.type, node: e.id, text: describe(e.id, st), level: e.status === "failed" ? "error" : "info" }],
      }
    }
    case "notice":
      return { ...s, log: [...s.log, { t: now(), type: e.type, text: e.message, level: "notice" }] }
    case "error": {
      const nodes = e.node ? { ...s.nodes, [e.node]: { ...s.nodes[e.node], status: "failed" as const, error: e.message } } : s.nodes
      return { ...s, nodes, error: e.message, log: [...s.log, { t: now(), type: e.type, node: e.node, text: e.message, level: "error" }] }
    }
    case "finished":
      return { ...s, running: false, seconds: e.seconds, log: [...s.log, { t: now(), type: e.type, text: `finished in ${e.seconds} s`, level: "info" }] }
  }
}

/** The node ids of one track, in reveal order (anchor scan first, walk back, encoders, GRU, scores). */
export function trackNodeIds(track: PlanTrack, anchorYear: number | null, window = 3): string[] {
  const p = track.id
  const ys = track.screenings
  const newest = anchorYear ?? ys[ys.length - 1]
  const back = [...ys].reverse()
  const ids: string[] = []
  back.forEach((y, i) => {
    ids.push(`${p}/scan:T${y}`)
    if (i === 0) ids.push(`${p}/anchor`)
    else ids.push(`${p}/walk:T${back[i - 1]}->T${y}`)
    ids.push(`${p}/cube:T${y}`)
  })
  ys.forEach((y) => ids.push(`${p}/enc:T${y}`, `${p}/emb:T${y}`))
  ys.slice(-window).forEach((y) => ids.push(`${p}/gru:T${y}`))
  ids.push(`${p}/stage1`, `${p}/tracker`, `${p}/outcome`)
  void newest
  return ids
}
