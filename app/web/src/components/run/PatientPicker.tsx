import { ChevronsUpDown } from "lucide-react"
import { useMemo, useState } from "react"
import { LabelBadge, SeenInTraining, SplitBadge } from "@/components/common"
import { Button } from "@/components/ui/button"
import { Command, CommandEmpty, CommandGroup, CommandInput, CommandItem, CommandList } from "@/components/ui/command"
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover"
import type { RegistryRow } from "@/lib/types"

/** Searchable combobox over stage2_valid patients (8k+): filtered by pid, at most 60 shown. */
export function PatientPicker({ patients, value, onChange, hideLabel }: {
  patients: RegistryRow[]
  value: number | null
  onChange: (pid: number) => void
  hideLabel?: boolean
}) {
  const [open, setOpen] = useState(false)
  const [q, setQ] = useState("")
  const shown = useMemo(() => {
    const t = q.trim()
    const list = t ? patients.filter((p) => String(p.pid).startsWith(t)) : patients
    return list.slice(0, 60)
  }, [patients, q])
  const cur = patients.find((p) => p.pid === value)
  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverTrigger asChild>
        <Button variant="outline" role="combobox" aria-expanded={open} className="w-[180px] justify-between font-mono">
          {value ?? "Pick a patient"}
          <ChevronsUpDown className="opacity-50" />
        </Button>
      </PopoverTrigger>
      <PopoverContent className="w-[340px] p-0" align="start">
        <Command shouldFilter={false}>
          <CommandInput placeholder="Search pid…" value={q} onValueChange={setQ} />
          <CommandList>
            <CommandEmpty>No Stage 2-valid patient with that pid.</CommandEmpty>
            <CommandGroup heading={`${patients.length.toLocaleString()} Stage 2-valid patients`}>
              {shown.map((p) => (
                <CommandItem key={p.pid} value={String(p.pid)} onSelect={() => { onChange(p.pid); setOpen(false) }}>
                  <span className="w-16 font-mono">{p.pid}</span>
                  <LabelBadge cancer={p.cancer} role={p.cohort_role} hidden={hideLabel} />
                  <SplitBadge split={p.split} />
                  <span className="text-[11px] text-muted-foreground">{p.years}</span>
                  {p.n_tracks > 0 && <span className="text-[10px] text-muted-foreground">· {p.n_tracks} trk</span>}
                  <SeenInTraining seen={p.seen_in_training} compact />
                </CommandItem>
              ))}
            </CommandGroup>
          </CommandList>
        </Command>
      </PopoverContent>
      {cur && !hideLabel && <span className="sr-only">{cur.cancer ? "cancer" : "no cancer"}</span>}
    </Popover>
  )
}
