import { Loader2, Play } from "lucide-react"
import { useState, type ComponentProps, type ReactNode } from "react"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { ApiError, useStartJob } from "@/lib/api"

/**
 * Starts a job. If its lane is busy (409) it offers to queue the job behind the running one.
 * onStarted gets the job id (use it with useJobEvents to show the live log).
 */
export function JobButton({ job: type, args, env, children, onStarted, icon = true, ...props }: {
  job: string
  args?: Record<string, unknown>
  env?: Record<string, unknown>
  children: ReactNode
  onStarted?: (jobId: string) => void
  icon?: boolean
} & Omit<ComponentProps<typeof Button>, "onClick">) {
  const start = useStartJob()
  const [busy, setBusy] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  const run = (queue: boolean) => {
    setError(null)
    start.mutate({ type, args, env, queue }, {
      onSuccess: (r) => {
        setBusy(null)
        onStarted?.(r.job_id)
      },
      onError: (e) => {
        if (e instanceof ApiError && e.status === 409) {
          const lanes = (e.detail as { lanes?: Record<string, { running: string | null }> })?.lanes
          setBusy(Object.values(lanes ?? {}).map((l) => l.running).filter(Boolean).join(", ") || "another job")
        } else setError(e.message)
      },
    })
  }

  return (
    <>
      <Button {...props} onClick={() => run(false)} disabled={props.disabled || start.isPending}>
        {start.isPending ? <Loader2 className="animate-spin" /> : icon ? <Play /> : null}
        {children}
      </Button>
      {error && <span className="text-xs text-destructive">{error}</span>}
      <Dialog open={busy !== null} onOpenChange={(o) => !o && setBusy(null)}>
        <DialogContent>
          <DialogHeader>
            <DialogTitle>Lane busy</DialogTitle>
            <DialogDescription>
              <span className="font-mono text-xs">{busy}</span> is running in the same lane. One job runs per lane at a time.
              Queue <b>{type}</b> to start automatically when it finishes?
            </DialogDescription>
          </DialogHeader>
          <DialogFooter>
            <Button variant="outline" onClick={() => setBusy(null)}>Cancel</Button>
            <Button onClick={() => run(true)}>Queue it</Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </>
  )
}
