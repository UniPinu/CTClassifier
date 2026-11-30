import { ChevronRight } from "lucide-react"
import { Link } from "react-router-dom"
import { EmptyState, KindDot, LabelBadge, Section, SplitBadge } from "@/components/common"
import { PatchTile, TrackStrip } from "@/components/images/PatchTile"
import { KIND } from "@/lib/colors"
import { num } from "@/lib/format"
import type { PatchInfo, RegistryRow, TrackInfo } from "@/lib/types"

const RunLink = ({ pid }: { pid: number }) => (
  <Link to={`/run?pid=${pid}`} className="inline-flex items-center text-xs font-medium text-foreground underline-offset-4 hover:underline">
    Run pipeline on this patient <ChevronRight className="size-3.5" />
  </Link>
)

/** Middle axial slice of every step-2 patch, ringed in its kind colour, with size and Stage 1 score. */
export function PatchesCard({ patches, r }: { patches: PatchInfo[]; r: RegistryRow }) {
  const inCohort = r.cohort_role !== "—"
  const split = patches[0]?.split ?? r.split
  return (
    <Section
      title="Patches (step 2)"
      description="72 mm cubes, middle axial slice, lung window. Click for three planes."
      action={patches.length ? <SplitBadge split={split} /> : undefined}
    >
      {patches.length ? (
        <div className="grid grid-cols-[repeat(auto-fill,minmax(112px,1fr))] gap-3">
          {patches.map((p) => (
            <PatchTile
              key={p.file}
              file={p.file}
              size={112}
              exists={p.exists}
              ring={KIND[p.kind]}
              caption={
                <span className="tabular flex flex-col">
                  <span className="flex items-center gap-1 text-foreground"><KindDot kind={p.kind} /> T{p.study_yr} · {p.kind}</span>
                  <span>
                    {p.size_mm > 0 ? `${num(p.size_mm, 1)} mm` : "no size"}
                    {" · "}
                    {p.score !== null ? <>score <b className="font-medium text-foreground">{p.score.toFixed(2)}</b></> : "no score"}
                  </span>
                </span>
              }
            />
          ))}
        </div>
      ) : inCohort ? (
        <EmptyState message="No patches yet for this patient. Step 2 (extract) cuts them." job="extract" jobLabel="Run step 2" />
      ) : (
        <div className="space-y-2">
          <EmptyState message="No patches: this participant is not in the cohort, so step 2 (extract) never cut cubes for them." />
          <RunLink pid={r.pid} />
        </div>
      )}
    </Section>
  )
}

/** One TrackStrip per track (T0 | T1 | T2), with nearest_mm and the tracker score per setting. */
export function TracksCard({ tracks, r, years }: { tracks: TrackInfo[]; r: RegistryRow; years: number[] }) {
  const inCohort = r.cohort_role !== "—"
  return (
    <Section title="Tracks (step 4a)" description="The same lesion followed back through earlier screenings. Caption: source · match · Stage 1 score.">
      {tracks.length ? (
        <ul className="space-y-5">
          {tracks.map((t) => {
            const settings = Object.entries(t.tracker ?? {})
            const nearest = t.cubes.filter((c) => c.nearest_mm !== null && c.nearest_mm !== undefined)
            return (
              <li key={t.track_id} className="space-y-2">
                <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs">
                  <span className="font-mono">{t.track_id}</span>
                  <LabelBadge cancer={t.label} />
                  <span className="text-muted-foreground">anchor T{t.anchor_yr}</span>
                  <SplitBadge split={t.split} />
                </div>
                <div className="overflow-x-auto pb-1 [contain:inline-size]">
                  <TrackStrip cubes={t.cubes} size={96} years={years} />
                </div>
                {nearest.length > 0 && (
                  <div className="tabular text-xs text-muted-foreground" title="Distance from the cube centre to the nearest radiologist box (or record) in that screening">
                    nearest lesion: {nearest.map((c) => `T${c.study_yr} ${num(c.nearest_mm, 1)} mm`).join(" · ")}
                  </div>
                )}
                <div className="flex flex-wrap items-center gap-1.5 text-xs">
                  <span className="text-muted-foreground">tracker score</span>
                  {settings.length ? settings.map(([k, v]) => (
                    <span key={k} className="tabular rounded-md border px-1.5 py-0.5">
                      <span className="text-muted-foreground">{k}</span> <b className="font-medium">{v.toFixed(2)}</b>
                    </span>
                  )) : <span className="text-muted-foreground">— (no prediction file covers this track; step 4c writes val predictions)</span>}
                </div>
              </li>
            )
          })}
        </ul>
      ) : inCohort ? (
        <EmptyState message="No tracks yet for this patient. Step 4a (tracks) builds them." job="tracks" jobLabel="Run step 4a" />
      ) : (
        <div className="space-y-2">
          <EmptyState message="No tracks: this participant is not in the cohort, so step 4a (tracks) never followed their lesions." />
          <RunLink pid={r.pid} />
        </div>
      )}
    </Section>
  )
}
