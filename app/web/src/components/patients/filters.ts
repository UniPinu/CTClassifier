// Patients-page filter state. It lives in the URL search params so the back button restores it.
import type { RegistryRow } from "@/lib/types"

export type Validity = "s2" | "s1" | "all"

export interface Filters {
  q: string
  valid: Validity
  split: string // "" | train | val | test | none
  label: string // "" | cancer | control | none
  boxes: string // "" | yes | no
  screens: string // "" | 0 | 1 | 2 | 3
  seen: string // "" | yes | no
  sort: string // "" | "<col>" | "-<col>"
}

export const DEFAULTS: Filters = { q: "", valid: "s2", split: "", label: "", boxes: "", screens: "", seen: "", sort: "" }

export function readFilters(p: URLSearchParams): Filters {
  const v = p.get("valid")
  return {
    q: p.get("q") ?? "",
    valid: v === "s1" || v === "all" ? v : "s2",
    split: p.get("split") ?? "",
    label: p.get("label") ?? "",
    boxes: p.get("boxes") ?? "",
    screens: p.get("screens") ?? "",
    seen: p.get("seen") ?? "",
    sort: p.get("sort") ?? "",
  }
}

/** Only non-default values go into the URL. */
export function writeFilters(f: Filters): URLSearchParams {
  const p = new URLSearchParams()
  for (const k of Object.keys(DEFAULTS) as (keyof Filters)[]) {
    if (f[k] !== DEFAULTS[k]) p.set(k, f[k])
  }
  return p
}

export function applyFilters(rows: RegistryRow[], f: Filters): RegistryRow[] {
  const q = f.q.trim()
  return rows.filter((r) => {
    if (f.valid === "s2" && !r.stage2_valid) return false
    if (f.valid === "s1" && !r.stage1_valid) return false
    if (f.split) {
      if (f.split === "none" ? r.split !== "—" : r.split !== f.split) return false
    }
    if (f.label === "cancer" && !r.cancer) return false
    if (f.label === "control" && r.cohort_role !== "control") return false
    if (f.label === "none" && r.cohort_role !== "—") return false
    if (f.boxes === "yes" && !r.sybil_years) return false
    if (f.boxes === "no" && r.sybil_years) return false
    if (f.screens !== "" && r.n_screens !== Number(f.screens)) return false
    if (f.seen === "yes" && !r.seen_in_training) return false
    if (f.seen === "no" && r.seen_in_training) return false
    if (q && !String(r.pid).includes(q)) return false
    return true
  })
}
