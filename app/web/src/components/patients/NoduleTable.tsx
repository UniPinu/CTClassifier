import { EmptyState, Section } from "@/components/common"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { num } from "@/lib/format"
import type { BoxSummary, Nodule, TimelineScreen } from "@/lib/types"
import { lobeWords } from "./bits"

const yn = (v: string | null) => v ?? <span className="text-muted-foreground">—</span>

/** Every nlst_ctab row with sct_ab_desc == 51, joined to the comparison read (nlst_ctabc). Codes as words. */
export function NoduleTable({ nodules }: { nodules: Nodule[] }) {
  return (
    <Section
      title="Nodules recorded by the trial"
      description="nlst_ctab (non-calcified nodule ≥ 4 mm) + comparison read (nlst_ctabc)"
      contentClassName="px-0 sm:px-6"
    >
      {nodules.length === 0 ? (
        <div className="px-4 sm:px-0">
          <EmptyState message="No nodule records for this participant in nlst_ctab." />
        </div>
      ) : (
        <div className="[contain:inline-size]">
        <Table className="min-w-[760px] text-xs">
          <TableHeader>
            <TableRow>
              <TableHead>year</TableHead>
              <TableHead>#</TableHead>
              <TableHead className="text-right">slice</TableHead>
              <TableHead>lobe</TableHead>
              <TableHead className="text-right">size (mm)</TableHead>
              <TableHead>margins</TableHead>
              <TableHead>density</TableHead>
              <TableHead>pre-existing</TableHead>
              <TableHead>growth</TableHead>
              <TableHead>density change</TableHead>
              <TableHead className="text-right">visible since</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {nodules.map((n) => (
              <TableRow key={`${n.study_yr}-${n.num}`}>
                <TableCell className="font-medium">T{n.study_yr}</TableCell>
                <TableCell className="tabular">{n.num}{n.found_after_comparison && <span className="text-muted-foreground" title="Found after the comparison read"> *</span>}</TableCell>
                <TableCell className="tabular text-right">{num(n.slice)}</TableCell>
                <TableCell>{lobeWords(n.lobe)}</TableCell>
                <TableCell className="tabular text-right">
                  {n.long_mm !== null ? `${num(n.long_mm)}${n.perp_mm !== null ? ` × ${num(n.perp_mm)}` : ""}` : "—"}
                </TableCell>
                <TableCell>{yn(n.margins)}</TableCell>
                <TableCell>{yn(n.density)}</TableCell>
                <TableCell>{yn(n.preexisting)}</TableCell>
                <TableCell>{n.growth === "yes" ? <span className="font-medium">yes</span> : yn(n.growth)}</TableCell>
                <TableCell>{yn(n.density_change)}</TableCell>
                <TableCell className="tabular text-right">{n.visible_days !== null ? `day ${num(n.visible_days)}` : "—"}</TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
        </div>
      )}
      {nodules.some((n) => n.found_after_comparison) && (
        <p className="px-4 pt-2 text-[11px] text-muted-foreground sm:px-0">* found only after comparing with the earlier scan.</p>
      )}
    </Section>
  )
}

/** Per screening: annotated slices and boxes (Sybil), grouped by year; the chosen series first. */
export function BoxesCard({ boxes, timeline }: { boxes: BoxSummary[]; timeline: TimelineScreen[] }) {
  const byYear = new Map<number, BoxSummary[]>()
  for (const b of boxes) byYear.set(b.study_yr, [...(byYear.get(b.study_yr) ?? []), b])
  const yrs = [...byYear.keys()].sort((a, b) => a - b)
  const hasAnnotations = boxes.some((b) => b.n_slices !== null && b.n_slices !== undefined)
  return (
    <Section title="Radiologist boxes (Sybil)" description="IDC nlst_sybil annotations, per screening">
      {!boxes.length ? (
        <EmptyState message="No radiologist boxes for this participant." />
      ) : !hasAnnotations ? (
        <p className="text-sm text-muted-foreground">
          Boxed screenings: {yrs.map((y) => `T${y}`).join(" · ")}. Slice counts need <code className="font-mono text-xs">annotations.json</code> (made by step 1).
        </p>
      ) : (
        <ul className="space-y-2 text-sm">
          {yrs.map((y) => {
            const tl = timeline.find((t) => t.study_yr === y)
            const chosen = tl?.series?.uid
            const list = [...byYear.get(y)!].sort((a, b) => Number(b.series === chosen) - Number(a.series === chosen))
            const main = list[0]
            const px = tl?.series?.pixel_mm
            const ext = main.max_extent_frac
            return (
              <li key={y} className="flex flex-wrap items-baseline gap-x-3 gap-y-0.5">
                <span className="font-medium">T{y}</span>
                <span className="tabular">{main.n_slices ?? "—"} slices · {main.n_boxes ?? "—"} boxes</span>
                {ext !== undefined && ext > 0 && (
                  <span className="tabular text-muted-foreground" title="Largest box side as a fraction of the image width; mm assumes a 512-pixel matrix">
                    lesion ≈ {px ? `${num(ext * 512 * px)} mm` : `${num(ext * 100, 1)}% of width`}
                  </span>
                )}
                {list.length > 1 && (
                  <span className="text-xs text-muted-foreground">
                    + {list.length - 1} other series ({list.slice(1).map((b) => `${b.n_slices ?? "—"} sl`).join(", ")})
                  </span>
                )}
                {main.series && chosen && main.series !== chosen && (
                  <span className="text-xs text-warning">not the chosen series</span>
                )}
              </li>
            )
          })}
        </ul>
      )}
    </Section>
  )
}
