import { ImageOff } from "lucide-react"
import { useState, type ReactNode } from "react"
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { img } from "@/lib/api"
import { cn } from "@/lib/utils"

type Source = "patch" | "track"

/** One cube's middle axial slice (lung window, red + at the centre). Click opens ImageZoom. */
export function PatchTile({ file, source = "patch", size = 120, caption, exists = true, onClick, className, ring }: {
  file: string; source?: Source; size?: number; caption?: ReactNode; exists?: boolean; onClick?: () => void; className?: string; ring?: string
}) {
  const [zoom, setZoom] = useState(false)
  const [broken, setBroken] = useState(false)
  const url = source === "patch" ? img.patch(file, 0, size * 2) : img.track(file, 0, size * 2)
  const missing = !exists || broken
  return (
    <figure className={cn("flex flex-col gap-1", className)} style={{ width: size }}>
      <button
        type="button"
        onClick={onClick ?? (() => !missing && setZoom(true))}
        className="overflow-hidden rounded-md bg-black outline-offset-2 focus-visible:outline-2"
        style={{ width: size, height: size, boxShadow: ring ? `0 0 0 2px ${ring}` : undefined }}
        title={file}
      >
        {missing ? (
          <div className="flex size-full flex-col items-center justify-center gap-1 bg-muted text-[10px] text-muted-foreground">
            <ImageOff className="size-4" /> not on disk
          </div>
        ) : (
          <img src={url} alt={file} width={size} height={size} loading="lazy" onError={() => setBroken(true)} />
        )}
      </button>
      {caption && <figcaption className="text-[11px] leading-tight text-muted-foreground">{caption}</figcaption>}
      {!onClick && <ImageZoom open={zoom} onOpenChange={setZoom} file={file} source={source} />}
    </figure>
  )
}

/** Axial, coronal and sagittal slices of a cube. */
export function ImageZoom({ open, onOpenChange, file, source = "patch", extra }: {
  open: boolean; onOpenChange: (o: boolean) => void; file: string; source?: Source; extra?: ReactNode
}) {
  const url = source === "patch" ? img.patch : img.track
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="sm:max-w-3xl">
        <DialogHeader>
          <DialogTitle className="font-mono text-sm">{file}</DialogTitle>
          <DialogDescription>72 mm cube, 1 mm voxels, lung window (−1000…400 HU). Red + = the centre the model is told to look at.</DialogDescription>
        </DialogHeader>
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
          {(["axial", "coronal", "sagittal"] as const).map((name, axis) => (
            <figure key={name} className="space-y-1">
              {open && <img src={url(file, axis, 320)} alt={name} className="w-full rounded-md bg-black" />}
              <figcaption className="text-center text-xs text-muted-foreground">{name}</figcaption>
            </figure>
          ))}
        </div>
        {extra}
      </DialogContent>
    </Dialog>
  )
}

/** T0 | T1 | T2 of one track, oldest left, with source and match under each cube. */
export function TrackStrip({ cubes, size = 96, years = [0, 1, 2], onClick }: {
  cubes: { study_yr: number; file: string; source: string; match: number | null; edge?: boolean; nearest_mm?: number | null; exists?: boolean; score?: number | null }[]
  size?: number
  years?: number[]
  onClick?: () => void
}) {
  const by = new Map(cubes.map((c) => [c.study_yr, c]))
  return (
    <div className="flex gap-2">
      {years.map((y) => {
        const c = by.get(y)
        if (!c) return (
          <div key={y} className="flex flex-col gap-1" style={{ width: size }}>
            <div className="flex items-center justify-center rounded-md border border-dashed text-[11px] text-muted-foreground" style={{ width: size, height: size }}>T{y} —</div>
          </div>
        )
        return (
          <PatchTile
            key={y}
            file={c.file}
            source="track"
            size={size}
            exists={c.exists}
            onClick={onClick}
            caption={
              <span className="tabular">
                <b className="font-medium text-foreground">T{y}</b> {c.source}
                {c.match !== null && c.match !== undefined && <> · {c.match.toFixed(2)}</>}
                {c.edge && <span className="text-warning"> · edge</span>}
                {c.score !== null && c.score !== undefined && <> · s {c.score.toFixed(2)}</>}
              </span>
            }
          />
        )
      })}
    </div>
  )
}
