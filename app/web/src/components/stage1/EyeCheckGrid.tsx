import { useMutation, useQueryClient } from "@tanstack/react-query"
import { Check, Download, ImageOff, Loader2, RefreshCw, Save, X, ZoomIn } from "lucide-react"
import { useEffect, useMemo, useState, type ReactNode } from "react"
import { EmptyState, KindDot, Section, SplitBadge } from "@/components/common"
import { ImageZoom } from "@/components/images/PatchTile"
import { Button } from "@/components/ui/button"
import { Skeleton } from "@/components/ui/skeleton"
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"
import { api, img, useApi } from "@/lib/api"
import { pct } from "@/lib/format"
import type { EyeCheckSample, Kind } from "@/lib/types"
import { cn } from "@/lib/utils"
import { download } from "./shared"

const N = 36
const QUESTION: Record<Kind, string> = {
  cancer: "Is the red + on the cancer (the boxed lesion)?",
  benign: "Did the blob finder put the red + on a nodule?",
  random: "Is the red + in open lung, away from any lesion?",
}

/** 36 random patches of one kind; click a tile to cycle unmarked → ✓ → ✗. Saves to app_data/eyecheck/{kind}.json. */
export function EyeCheckGrid() {
  const [kind, setKind] = useState<Kind>("benign")
  const [seed, setSeed] = useState(() => Math.floor(Math.random() * 100000))
  const { data, isLoading, isFetching, error } = useApi<EyeCheckSample>(`/stage1/eyecheck/${kind}?sample=${N}&seed=${seed}`, { staleTime: Infinity })
  const [marks, setMarks] = useState<Record<string, boolean>>({})
  const [zoom, setZoom] = useState<string | null>(null)
  const qc = useQueryClient()

  // start from what is already saved for the files in this sample
  useEffect(() => {
    if (!data) return
    const m: Record<string, boolean> = {}
    for (const t of data.tiles) if (data.saved.marks[t.file] !== undefined) m[t.file] = data.saved.marks[t.file]
    setMarks(m)
  }, [data])

  const save = useMutation({
    mutationFn: () => {
      // tiles that were saved before but are unmarked now: null removes the saved mark
      const payload: Record<string, boolean | null> = { ...marks }
      for (const t of data?.tiles ?? []) if (data?.saved.marks[t.file] !== undefined && marks[t.file] === undefined) payload[t.file] = null
      return api<EyeCheckSample["saved"]>(`/stage1/eyecheck/${kind}`, { method: "POST", json: { marks: payload } })
    },
    onSuccess: (saved) => {
      qc.setQueryData<EyeCheckSample>([`/stage1/eyecheck/${kind}?sample=${N}&seed=${seed}`], (d) => (d ? { ...d, saved } : d))
      qc.invalidateQueries({ queryKey: ["/stage1/data"] })
      qc.invalidateQueries({ queryKey: ["/status"] })
    },
  })

  const vals = Object.values(marks)
  const hits = vals.filter(Boolean).length
  const dirty = useMemo(() => !!data && Object.entries(marks).some(([f, v]) => data.saved.marks[f] !== v), [data, marks])
  const saved = data?.saved

  const cycle = (file: string) =>
    setMarks((m) => {
      const n = { ...m }
      if (m[file] === undefined) n[file] = true
      else if (m[file]) n[file] = false
      else delete n[file]
      return n
    })

  const exportJson = () => saved && download(`eyecheck_${kind}.json`, JSON.stringify({ kind, ...saved }, null, 1))
  const exportCsv = () =>
    saved && download(`eyecheck_${kind}.csv`, ["file,hit", ...Object.entries(saved.marks).map(([f, v]) => `${f},${v ? 1 : 0}`)].join("\n") + "\n", "text/csv")

  return (
    <Section
      title="Eye check"
      description={<>{QUESTION[kind]} Click a tile: unmarked → ✓ → ✗. The saved hit rate goes in the report.</>}
      action={
        <ToggleGroup type="single" variant="outline" size="sm" value={kind} onValueChange={(v) => v && setKind(v as Kind)}>
          {(["cancer", "benign", "random"] as Kind[]).map((k) => (
            <ToggleGroupItem key={k} value={k} className="gap-1.5 px-2.5"><KindDot kind={k} /> {k}</ToggleGroupItem>
          ))}
        </ToggleGroup>
      }
    >
      <div className="mb-3 flex flex-wrap items-center gap-x-4 gap-y-2 text-sm">
        <span className="tabular">
          This sample: <b>{vals.length ? pct(hits / vals.length) : "—"}</b>{" "}
          <span className="text-muted-foreground">({hits} ✓ / {vals.length} marked of {data?.tiles.length ?? N})</span>
        </span>
        <span className="tabular text-muted-foreground">
          Saved: <b className="text-foreground">{saved?.hit_rate !== undefined && saved.hit_rate !== null ? pct(saved.hit_rate, 1) : "—"}</b>
          {saved?.n ? ` (${saved.hits ?? 0} / ${saved.n}, ${saved.updated ?? ""})` : " (nothing saved yet)"}
        </span>
        <div className="ml-auto flex flex-wrap gap-2">
          <Button size="sm" variant="outline" onClick={() => setSeed(Math.floor(Math.random() * 100000))} disabled={isFetching}>
            <RefreshCw className={cn(isFetching && "animate-spin")} /> New sample
          </Button>
          <Button size="sm" onClick={() => save.mutate()} disabled={!dirty || save.isPending || !vals.length}>
            {save.isPending ? <Loader2 className="animate-spin" /> : <Save />} Save
          </Button>
          <Button size="sm" variant="outline" onClick={exportJson} disabled={!saved?.n}><Download /> JSON</Button>
          <Button size="sm" variant="outline" onClick={exportCsv} disabled={!saved?.n}><Download /> CSV</Button>
        </div>
      </div>
      {save.error && <p className="mb-2 text-xs text-destructive">{save.error.message}</p>}
      {error ? (
        <EmptyState message={`Could not load patches: ${error.message}. Step 2 (extract) writes them.`} job="extract" jobLabel="Run step 2" />
      ) : isLoading || !data ? (
        <div className="grid grid-cols-3 gap-2 sm:grid-cols-6 lg:grid-cols-9">
          {Array.from({ length: N }, (_, i) => <Skeleton key={i} className="aspect-square w-full" />)}
        </div>
      ) : !data.tiles.length ? (
        <EmptyState message={`No ${kind} patches on disk. Step 2 (extract) writes them.`} job="extract" jobLabel="Run step 2" />
      ) : (
        <div className="grid grid-cols-3 gap-2 sm:grid-cols-6 lg:grid-cols-9">
          {data.tiles.map((t) => (
            <EyeTile key={t.file} file={t.file} mark={marks[t.file]} onClick={() => cycle(t.file)} onZoom={() => setZoom(t.file)}
              caption={<><span className="font-mono">{t.pid}</span> T{t.study_yr} · {t.size_mm} mm <SplitBadge split={t.split} className="px-1 py-0 text-[9px]" /></>} />
          ))}
        </div>
      )}
      <ImageZoom open={zoom !== null} onOpenChange={(o) => !o && setZoom(null)} file={zoom ?? ""} />
    </Section>
  )
}

function EyeTile({ file, mark, onClick, onZoom, caption }: {
  file: string; mark: boolean | undefined; onClick: () => void; onZoom: () => void; caption: ReactNode
}) {
  const [broken, setBroken] = useState(false)
  const ring = mark === true ? "var(--success)" : mark === false ? "var(--destructive)" : undefined
  return (
    <figure className="min-w-0 space-y-1">
      <div className="group relative">
        <button type="button" onClick={onClick} title={`${file}: click to mark`}
          className="block aspect-square w-full overflow-hidden rounded-md bg-black outline-offset-2 focus-visible:outline-2"
          style={{ boxShadow: ring ? `0 0 0 3px ${ring}` : undefined }}>
          {broken ? (
            <div className="flex size-full flex-col items-center justify-center gap-1 bg-muted text-[10px] text-muted-foreground"><ImageOff className="size-4" /> not on disk</div>
          ) : (
            <img src={img.patch(file, 0, 192)} alt={file} loading="lazy" className="size-full object-cover" onError={() => setBroken(true)} />
          )}
        </button>
        {mark !== undefined && (
          <span className="pointer-events-none absolute top-1 left-1 flex size-5 items-center justify-center rounded-full text-white"
            style={{ background: mark ? "var(--success)" : "var(--destructive)" }}>
            {mark ? <Check className="size-3.5" /> : <X className="size-3.5" />}
          </span>
        )}
        <button type="button" onClick={onZoom} aria-label="Zoom"
          className="absolute top-1 right-1 flex size-6 items-center justify-center rounded-md bg-black/60 text-white opacity-70 hover:opacity-100 sm:opacity-0 sm:group-hover:opacity-100">
          <ZoomIn className="size-3.5" />
        </button>
      </div>
      <figcaption className="truncate text-[10px] leading-tight text-muted-foreground" title={file}>{caption}</figcaption>
    </figure>
  )
}

