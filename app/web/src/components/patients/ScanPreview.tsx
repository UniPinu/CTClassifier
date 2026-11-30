import { useState } from "react"
import { Section } from "@/components/common"
import { JobButton } from "@/components/jobs/JobButton"
import { JobCard } from "@/components/jobs/LogView"
import { img } from "@/lib/api"
import type { TimelineScreen } from "@/lib/types"

function caption(name: string) {
  const m = name.match(/_T\d+_(.+)\.png$/)
  const rest = m?.[1] ?? name
  const n = rest.match(/^nodule(\d+)_slice(\d+)$/)
  return n ? `record ${Number(n[1]) + 1}, slice ${n[2]}` : rest
}

/**
 * "Load scan preview" per screening: a preview job downloads the chosen series, renders mid-slices and the
 * nodule slices to app_data/previews, then deletes the DICOM. The patient query refetches when the job ends.
 */
export function ScanPreview({ pid, screens, previews, version }: { pid: number; screens: TimelineScreen[]; previews: string[]; version: number }) {
  const [jobs, setJobs] = useState<Record<number, string>>({})
  const usable = screens.filter((s) => s.series !== null)
  return (
    <Section title="Scan preview" description="Optional: downloads one series (data lane), renders slices, deletes the DICOM.">
      {!usable.length ? (
        <p className="text-sm text-muted-foreground">No usable series to preview.</p>
      ) : (
        <div className="space-y-4">
          {usable.map((s) => {
            const mine = previews.filter((p) => p.startsWith(`${pid}_T${s.study_yr}_`))
            const jobId = jobs[s.study_yr]
            return (
              <div key={s.study_yr} className="space-y-2">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="w-8 text-sm font-medium">T{s.study_yr}</span>
                  <JobButton
                    job="preview"
                    args={{ pid, yr: s.study_yr }}
                    size="sm"
                    variant="outline"
                    onStarted={(id) => setJobs((j) => ({ ...j, [s.study_yr]: id }))}
                  >
                    {mine.length ? "Reload scan preview" : "Load scan preview"}
                  </JobButton>
                  {s.series?.size_mb !== null && s.series?.size_mb !== undefined && (
                    <span className="tabular text-xs text-muted-foreground">≈ {Math.round(s.series.size_mb)} MB download</span>
                  )}
                </div>
                {jobId && <JobCard jobId={jobId} title={`preview T${s.study_yr}`} logClassName="h-32" />}
                {mine.length > 0 && (
                  <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-4">
                    {mine.map((name) => (
                      <figure key={name} className="space-y-1">
                        <a href={img.preview(name)} target="_blank" rel="noreferrer">
                          <img src={`${img.preview(name)}?v=${version}`} alt={name} loading="lazy" className="aspect-square w-full rounded-md bg-black object-contain" />
                        </a>
                        <figcaption className="text-center text-[11px] text-muted-foreground">{caption(name)}</figcaption>
                      </figure>
                    ))}
                  </div>
                )}
              </div>
            )
          })}
        </div>
      )}
    </Section>
  )
}
