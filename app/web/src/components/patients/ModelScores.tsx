import { ChevronRight } from "lucide-react"
import { Link } from "react-router-dom"
import { KindDot, SeenInTraining, Section, SplitBadge } from "@/components/common"
import { SERIES } from "@/lib/colors"
import type { Kind, PatchInfo, RegistryRow, TrackInfo } from "@/lib/types"

function Chain({ items }: { items: { yr: number; v: number }[] }) {
  return (
    <span className="tabular inline-flex flex-wrap items-baseline gap-x-1">
      {items.map((it, i) => (
        <span key={it.yr}>
          {i > 0 && <span className="text-muted-foreground">→ </span>}
          <span className="text-[11px] text-muted-foreground">T{it.yr}</span> <b className="font-medium">{it.v.toFixed(2)}</b>
        </span>
      ))}
    </span>
  )
}

/** Stage 1 score per cube and tracker score per track, from the latest prediction files. */
export function ModelScores({ r, patches, tracks }: { r: RegistryRow; patches: PatchInfo[]; tracks: TrackInfo[] }) {
  // Stage 1 per screening, one chain per patch kind (highest score when a screening has several patches of a kind)
  const byKind = new Map<Kind, Map<number, number>>()
  for (const p of patches) {
    if (p.score === null) continue
    const m = byKind.get(p.kind) ?? new Map<number, number>()
    m.set(p.study_yr, Math.max(m.get(p.study_yr) ?? -1, p.score))
    byKind.set(p.kind, m)
  }
  const kinds = (["cancer", "benign", "random"] as Kind[]).filter((k) => byKind.has(k))
  const trackChains = tracks
    .map((t) => ({ t, items: t.cubes.filter((c) => c.score !== null && c.score !== undefined).map((c) => ({ yr: c.study_yr, v: c.score as number })) }))
    .filter((x) => x.items.length)
  const trackerRows = tracks.filter((t) => Object.keys(t.tracker ?? {}).length)
  const nothing = !kinds.length && !trackChains.length && !trackerRows.length
  const split = patches[0]?.split ?? tracks[0]?.split ?? r.split

  return (
    <Section
      title="Model scores"
      description="From the latest prediction files. Scores, not probabilities."
      action={!nothing ? <span className="flex items-center gap-2"><SplitBadge split={split} /><SeenInTraining seen={r.seen_in_training} compact /></span> : undefined}
    >
      {nothing ? (
        <div className="flex flex-col items-start gap-2 rounded-lg border border-dashed p-4 text-sm text-muted-foreground">
          <span>
            No stored scores for this patient (prediction files cover the val split only).
          </span>
          <Link to={`/run?pid=${r.pid}`} className="inline-flex items-center text-xs font-medium text-foreground underline-offset-4 hover:underline">
            Run pipeline to compute <ChevronRight className="size-3.5" />
          </Link>
        </div>
      ) : (
        <div className="grid gap-4 md:grid-cols-2">
          <div className="space-y-2">
            <h4 className="text-xs font-medium" style={{ color: SERIES.stage1 }}>Stage 1 score per screening</h4>
            {kinds.length || trackChains.length ? (
              <ul className="space-y-1.5 text-sm">
                {kinds.map((k) => (
                  <li key={k} className="flex flex-wrap items-baseline gap-2">
                    <span className="inline-flex w-24 items-center gap-1.5 text-xs text-muted-foreground"><KindDot kind={k} /> {k} patch</span>
                    <Chain items={[...byKind.get(k)!].sort((a, b) => a[0] - b[0]).map(([yr, v]) => ({ yr, v }))} />
                  </li>
                ))}
                {trackChains.map(({ t, items }) => (
                  <li key={t.track_id} className="flex flex-wrap items-baseline gap-2">
                    <span className="w-24 truncate font-mono text-[11px] text-muted-foreground">{t.track_id}</span>
                    <Chain items={items} />
                  </li>
                ))}
              </ul>
            ) : (
              <p className="text-sm text-muted-foreground">Run pipeline to compute.</p>
            )}
          </div>
          <div className="space-y-2">
            <h4 className="text-xs font-medium" style={{ color: SERIES.tracker }}>Tracker score per track</h4>
            {trackerRows.length ? (
              <ul className="space-y-1.5 text-sm">
                {trackerRows.map((t) => (
                  <li key={t.track_id} className="flex flex-wrap items-baseline gap-2">
                    <span className="w-24 truncate font-mono text-[11px] text-muted-foreground">{t.track_id}</span>
                    <span className="tabular flex flex-wrap gap-x-3">
                      {Object.entries(t.tracker!).map(([k, v]) => (
                        <span key={k}><span className="text-[11px] text-muted-foreground">{k}</span> <b className="font-medium">{v.toFixed(2)}</b></span>
                      ))}
                    </span>
                  </li>
                ))}
              </ul>
            ) : (
              <p className="text-sm text-muted-foreground">
                Run pipeline to compute. <Link to={`/run?pid=${r.pid}`} className="text-foreground underline-offset-4 hover:underline">Open Run ▸</Link>
              </p>
            )}
          </div>
        </div>
      )}
    </Section>
  )
}
