import { Square } from "lucide-react"
import { useEffect, useRef } from "react"
import { Button } from "@/components/ui/button"
import { Progress } from "@/components/ui/progress"
import { useStopJob } from "@/lib/api"
import { useJobEvents } from "@/lib/sse"
import { cn } from "@/lib/utils"
import { StatusPill } from "../common"

export function LogView({ lines, className }: { lines: string[]; className?: string }) {
  const ref = useRef<HTMLPreElement>(null)
  const stick = useRef(true)
  useEffect(() => {
    const el = ref.current
    if (el && stick.current) el.scrollTop = el.scrollHeight
  }, [lines])
  return (
    <pre
      ref={ref}
      onScroll={(e) => {
        const el = e.currentTarget
        stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < 30
      }}
      className={cn("h-64 overflow-auto rounded-md bg-muted/60 p-3 font-mono text-[11px] leading-relaxed whitespace-pre-wrap", className)}
    >
      {lines.length ? lines.join("\n") : <span className="text-muted-foreground">No output yet.</span>}
    </pre>
  )
}

/** A job's live status, progress bar (when it reports done/total or epoch/total), log and Stop button. */
export function JobCard({ jobId, title, className, logClassName }: { jobId: string; title?: string; className?: string; logClassName?: string }) {
  const s = useJobEvents(jobId)
  const stop = useStopJob()
  const p = s.progress
  const done = Number(p.done ?? p.epoch ?? NaN)
  const total = Number(p.total ?? NaN)
  const frac = Number.isFinite(done) && Number.isFinite(total) && total > 0 ? done / total : null
  return (
    <div className={cn("space-y-2 rounded-lg border p-3", className)}>
      <div className="flex items-center justify-between gap-2">
        <div className="min-w-0">
          <div className="truncate text-sm font-medium">{title ?? jobId}</div>
          <div className="font-mono text-[11px] text-muted-foreground">{jobId}</div>
        </div>
        <div className="flex items-center gap-2">
          <StatusPill status={s.status} />
          {(s.status === "running" || s.status === "queued") && (
            <Button size="sm" variant="outline" onClick={() => stop.mutate(jobId)}>
              <Square /> Stop
            </Button>
          )}
        </div>
      </div>
      {frac !== null && (
        <div className="flex items-center gap-2 text-xs text-muted-foreground">
          <Progress value={frac * 100} className="h-1.5" />
          <span className="tabular shrink-0">{done} / {total}</span>
        </div>
      )}
      <LogView lines={s.lines} className={logClassName} />
    </div>
  )
}
