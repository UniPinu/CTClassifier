import { Search, X } from "lucide-react"
import type { KeyboardEvent } from "react"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"
import { DEFAULTS, type Filters, type Validity } from "./filters"

const ANY = "any"

function FilterSelect({ label, value, onChange, options }: {
  label: string; value: string; onChange: (v: string) => void; options: [string, string][]
}) {
  return (
    <Select value={value || ANY} onValueChange={(v) => onChange(v === ANY ? "" : v)}>
      <SelectTrigger size="sm" className="min-w-0 gap-1 text-xs" aria-label={label}>
        <span className="text-muted-foreground">{label}:</span>
        <SelectValue />
      </SelectTrigger>
      <SelectContent>
        <SelectItem value={ANY}>any</SelectItem>
        {options.map(([v, l]) => <SelectItem key={v} value={v}>{l}</SelectItem>)}
      </SelectContent>
    </Select>
  )
}

export function PatientFilters({ f, set, onSearchKey }: {
  f: Filters
  set: (patch: Partial<Filters>) => void
  /** ↑/↓/Enter from the search box drive the table highlight. */
  onSearchKey?: (e: KeyboardEvent<HTMLInputElement>) => void
}) {
  const dirty = (["split", "label", "boxes", "screens", "seen", "q"] as const).some((k) => f[k] !== DEFAULTS[k]) || f.valid !== DEFAULTS.valid
  return (
    <div className="flex flex-col gap-2">
      <div className="flex flex-wrap items-center gap-2">
        <div className="relative w-full sm:w-48">
          <Search className="pointer-events-none absolute top-1/2 left-2 size-3.5 -translate-y-1/2 text-muted-foreground" />
          <Input
            value={f.q}
            onChange={(e) => set({ q: e.target.value.replace(/\D/g, "") })}
            onKeyDown={onSearchKey}
            placeholder="Search pid…"
            inputMode="numeric"
            className="h-7 pl-7 text-xs"
            aria-label="Search pid"
          />
        </div>
        <div className="flex items-center gap-1.5 text-xs">
          <span className="text-muted-foreground">Valid for</span>
          <ToggleGroup
            type="single"
            size="sm"
            variant="outline"
            spacing={0}
            value={f.valid}
            onValueChange={(v) => v && set({ valid: v as Validity })}
          >
            {(["s2", "s1", "all"] as const).map((v) => (
              <ToggleGroupItem key={v} value={v} className="text-xs data-[state=on]:bg-foreground data-[state=on]:text-background">
                {v === "s2" ? "Stage 2" : v === "s1" ? "Stage 1" : "All"}
              </ToggleGroupItem>
            ))}
          </ToggleGroup>
        </div>
      </div>
      <div className="flex flex-wrap items-center gap-2">
        <FilterSelect label="Split" value={f.split} onChange={(v) => set({ split: v })}
          options={[["train", "train"], ["val", "val"], ["test", "test"], ["none", "not in cohort"]]} />
        <FilterSelect label="Label" value={f.label} onChange={(v) => set({ label: v })}
          options={[["cancer", "cancer"], ["control", "control"], ["none", "not in cohort"]]} />
        <FilterSelect label="Has boxes" value={f.boxes} onChange={(v) => set({ boxes: v })}
          options={[["yes", "yes"], ["no", "no"]]} />
        <FilterSelect label="Screens" value={f.screens} onChange={(v) => set({ screens: v })}
          options={[["0", "0"], ["1", "1"], ["2", "2"], ["3", "3"]]} />
        <FilterSelect label="Seen in training" value={f.seen} onChange={(v) => set({ seen: v })}
          options={[["yes", "yes"], ["no", "no"]]} />
        {dirty && (
          <Button size="sm" variant="ghost" className="text-xs" onClick={() => set({ ...DEFAULTS, sort: f.sort })}>
            <X /> Reset
          </Button>
        )}
      </div>
    </div>
  )
}
