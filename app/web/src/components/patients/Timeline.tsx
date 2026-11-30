import type { ReactNode } from "react"
import { FileText, ScanSearch, Stethoscope } from "lucide-react"
import { Section } from "@/components/common"
import { KIND } from "@/lib/colors"
import { num } from "@/lib/format"
import type { Outcome, TimelineScreen } from "@/lib/types"
import { cn } from "@/lib/utils"

function Dot({ color, hollow }: { color?: string; hollow?: boolean }) {
  return (
    <span
      className="relative z-10 block size-3 rounded-full border-2 bg-card"
      style={{ borderColor: color ?? "var(--foreground)", background: hollow ? "var(--card)" : color ?? "var(--foreground)" }}
    />
  )
}

/** One column per screening (chosen series details, record and box markers), then a diagnosis marker. */
export function Timeline({ screens, outcome, anchorYear }: { screens: TimelineScreen[]; outcome: Outcome; anchorYear: number | null }) {
  const dx = outcome.cancer && outcome.dx_year !== null
  if (!screens.length) {
    return (
      <Section title="Timeline" description="CT screenings in the IDC index">
        <p className="text-sm text-muted-foreground">No CT series for this participant in the IDC index.</p>
      </Section>
    )
  }
  const cols = screens.length + (dx ? 1 : 0)
  return (
    <Section title="Timeline" description="Chosen series per screening (same filters as step 1)">
      <div className="relative">
        {/* the axis: horizontal from sm up, vertical on phones */}
        <div className="absolute top-1.5 right-4 left-1.5 hidden h-px bg-border sm:block" />
        <div className="absolute top-1.5 bottom-4 left-1.5 w-px bg-border sm:hidden" />
        <ol className="grid gap-4 sm:[grid-template-columns:var(--cols)] sm:gap-3" style={{ ["--cols" as string]: `repeat(${cols}, minmax(0, 1fr))` }}>
            {screens.map((s) => {
              const usable = s.series !== null && s.n_usable > 0
              const day = outcome.scr_days[s.study_yr]
              return (
                <li key={s.study_yr} className="flex gap-3 sm:flex-col sm:gap-2">
                  <Dot hollow={!usable} />
                  <div className="min-w-0 space-y-1 text-xs">
                    <div className="flex items-baseline gap-2">
                      <span className="text-sm font-semibold">T{s.study_yr}</span>
                      {day !== null && day !== undefined && <span className="tabular text-muted-foreground">day {num(day)}</span>}
                      {anchorYear === s.study_yr && <span className="rounded bg-muted px-1 text-[10px] text-muted-foreground" title="Newest screening with a locatable lesion">anchor</span>}
                    </div>
                    {s.series ? (
                      <div className="tabular space-y-0.5 text-muted-foreground">
                        <div className="text-foreground">
                          {s.series.thickness !== null ? `${s.series.thickness} mm` : "— mm"} · {s.series.slices ?? "—"} slices
                        </div>
                        <div className="truncate" title={`${s.series.manufacturer ?? ""} ${s.series.model ?? ""}`}>
                          {[shortMaker(s.series.manufacturer), s.series.model].filter(Boolean).join(" ") || "—"}
                        </div>
                        <div>kernel {s.series.kernel ?? "—"} · {s.series.size_mb !== null ? `${num(s.series.size_mb)} MB` : "—"}</div>
                        <div>{s.n_usable} of {s.n_series} series usable</div>
                      </div>
                    ) : (
                      <div className="text-muted-foreground">no usable series ({s.n_series} in IDC)</div>
                    )}
                    <div className="flex flex-wrap gap-1.5 pt-0.5">
                      <Marker on={s.n_records > 0} icon={<FileText className="size-3" />}>
                        {s.n_records ? `records: ${s.n_records}` : "no records"}
                      </Marker>
                      <Marker on={s.box} icon={<ScanSearch className="size-3" />}>
                        {s.box ? `box ▣ ${s.box_slices} sl` : "no box"}
                      </Marker>
                    </div>
                  </div>
                </li>
              )
            })}
            {dx && (
              <li className="flex gap-3 sm:flex-col sm:gap-2">
                <Dot color={KIND.cancer} />
                <div className="space-y-1 text-xs">
                  <div className="flex items-center gap-1.5 text-sm font-semibold" style={{ color: KIND.cancer }}>
                    <Stethoscope className="size-3.5" /> diagnosis
                  </div>
                  <div className="tabular text-muted-foreground">
                    T{outcome.dx_year}
                    {outcome.days_after_last_screen !== null && <> + {num(outcome.days_after_last_screen)} d</>}
                    {outcome.dx_days !== null && <> · day {num(outcome.dx_days)}</>}
                  </div>
                  {outcome.histology && <div className="text-muted-foreground">{outcome.histology}{outcome.stage && `, stage ${outcome.stage}`}</div>}
                </div>
              </li>
            )}
        </ol>
      </div>
    </Section>
  )
}

function Marker({ on, icon, children }: { on: boolean; icon: ReactNode; children: ReactNode }) {
  return (
    <span className={cn("inline-flex items-center gap-1 rounded-md border px-1.5 py-0.5 text-[11px]", on ? "border-foreground/30 text-foreground" : "border-dashed text-muted-foreground")}>
      {icon}{children}
    </span>
  )
}

function shortMaker(m: string | null) {
  if (!m) return null
  const u = m.toUpperCase()
  if (u.startsWith("GE")) return "GE"
  if (u.startsWith("SIEMENS")) return "Siemens"
  if (u.startsWith("PHILIPS")) return "Philips"
  if (u.startsWith("TOSHIBA")) return "Toshiba"
  return m
}
