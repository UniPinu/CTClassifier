import { useEffect, useRef } from "react"
import { cn } from "@/lib/utils"
import type { LogEntry } from "./runState"

export function EventLog({ log, onSelect, className }: { log: LogEntry[]; onSelect: (fullId: string) => void; className?: string }) {
  const ref = useRef<HTMLDivElement>(null)
  useEffect(() => {
    const el = ref.current
    if (el) el.scrollTop = el.scrollHeight
  }, [log.length])
  return (
    <div ref={ref} className={cn("h-72 overflow-auto rounded-md bg-muted/50 p-2 font-mono text-[11px]", className)}>
      {log.length === 0 && <p className="text-muted-foreground">Events appear here as the run progresses.</p>}
      {log.map((e, i) => (
        <button
          key={i}
          type="button"
          disabled={!e.node}
          onClick={() => e.node && onSelect(e.node)}
          className={cn("flex w-full gap-2 rounded px-1 py-0.5 text-left enabled:hover:bg-accent",
            e.level === "error" && "text-destructive", e.level === "notice" && "text-warning")}
        >
          <span className="shrink-0 text-muted-foreground">{e.t}</span>
          {e.node && <span className="shrink-0 text-muted-foreground">{e.node.split("/")[0]}</span>}
          <span className="min-w-0">{e.text}</span>
        </button>
      ))}
    </div>
  )
}
