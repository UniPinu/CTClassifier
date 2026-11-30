import { AlertTriangle, CheckCircle2, CircleDashed, Clock, Loader2, Square, XCircle } from "lucide-react"
import type { ReactNode } from "react"
import { Badge } from "@/components/ui/badge"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Skeleton } from "@/components/ui/skeleton"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import { KIND, SPLIT_STYLE } from "@/lib/colors"
import { auc, ci } from "@/lib/format"
import type { AucCi, JobStatus } from "@/lib/types"
import { cn } from "@/lib/utils"
import { JobButton } from "./jobs/JobButton"

export function SplitBadge({ split, className }: { split: string | null | undefined; className?: string }) {
  const s = split ?? "—"
  return (
    <span className={cn("inline-flex items-center rounded-md px-1.5 py-0.5 text-[11px] font-medium", SPLIT_STYLE[s] ?? SPLIT_STYLE["—"], className)}>
      {s}
    </span>
  )
}

/** Coloured dot + word. label: true/1 = cancer, false/0 = control (or benign), null = not in cohort. */
export function LabelBadge({ cancer, role, hidden }: { cancer: boolean | number | null; role?: string; hidden?: boolean }) {
  if (hidden) return <span className="text-xs text-muted-foreground">● hidden</span>
  if (cancer === null || cancer === undefined) return <span className="text-xs text-muted-foreground">—</span>
  const yes = cancer === true || cancer === 1
  return (
    <span className="inline-flex items-center gap-1.5 text-xs">
      <span className="size-2 rounded-full" style={{ background: yes ? KIND.cancer : "transparent", border: `1.5px solid ${yes ? KIND.cancer : "#8a8a8a"}` }} />
      {yes ? "cancer" : role === "—" ? "no cancer" : "control"}
    </span>
  )
}

export function KindDot({ kind }: { kind: keyof typeof KIND }) {
  return <span className="inline-block size-2 rounded-full" style={{ background: KIND[kind] }} />
}

export function SeenInTraining({ seen, compact }: { seen: boolean; compact?: boolean }) {
  if (!seen) return compact ? null : <span className="text-xs text-success">✓ not seen in training</span>
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <span className="inline-flex items-center gap-1 text-xs text-warning">
          <AlertTriangle className="size-3.5" />
          {!compact && "seen in training"}
        </span>
      </TooltipTrigger>
      <TooltipContent>This patient is in the training split: its model scores are optimistic.</TooltipContent>
    </Tooltip>
  )
}

/** "0.945 [0.920, 0.967]" with the split badge. Scores are never called probabilities. */
export function AucText({ v, split, big, className }: { v: AucCi | null | undefined; split?: string; big?: boolean; className?: string }) {
  return (
    <span className={cn("tabular inline-flex flex-wrap items-baseline gap-x-1.5", className)}>
      <span className={cn(big ? "text-2xl font-semibold" : "font-medium")}>{auc(v?.auc)}</span>
      <span className="text-xs text-muted-foreground">{ci(v?.lo, v?.hi)}</span>
      {split && <SplitBadge split={split} />}
    </span>
  )
}

export function MetricCard({ title, children, footer, className }: { title: ReactNode; children: ReactNode; footer?: ReactNode; className?: string }) {
  return (
    <Card size="sm" className={className}>
      <CardHeader>
        <CardDescription>{title}</CardDescription>
        <CardTitle className="tabular">{children}</CardTitle>
      </CardHeader>
      {footer && <CardContent className="text-xs text-muted-foreground">{footer}</CardContent>}
    </Card>
  )
}

export function Section({ title, description, action, children, className, contentClassName }: {
  title: ReactNode; description?: ReactNode; action?: ReactNode; children: ReactNode; className?: string; contentClassName?: string
}) {
  return (
    <Card className={className}>
      <CardHeader className="flex flex-row items-start justify-between gap-3">
        <div className="space-y-1">
          <CardTitle>{title}</CardTitle>
          {description && <CardDescription>{description}</CardDescription>}
        </div>
        {action}
      </CardHeader>
      <CardContent className={contentClassName}>{children}</CardContent>
    </Card>
  )
}

/** Every card that depends on an output file says which step makes it and offers the button that runs it. */
export function EmptyState({ message, job, jobLabel, args }: { message: ReactNode; job?: string; jobLabel?: string; args?: Record<string, unknown> }) {
  return (
    <div className="flex flex-col items-start gap-3 rounded-lg border border-dashed p-4 text-sm text-muted-foreground">
      <span className="flex items-center gap-2"><CircleDashed className="size-4" /> {message}</span>
      {job && <JobButton job={job} args={args} size="sm" variant="outline">{jobLabel ?? `Run ${job}`}</JobButton>}
    </div>
  )
}

export function StatusPill({ status }: { status: JobStatus | string | null | undefined }) {
  const map: Record<string, { icon: ReactNode; cls: string }> = {
    running: { icon: <Loader2 className="size-3.5 animate-spin" />, cls: "text-sky-600 dark:text-sky-400" },
    queued: { icon: <Clock className="size-3.5" />, cls: "text-muted-foreground" },
    done: { icon: <CheckCircle2 className="size-3.5" />, cls: "text-success" },
    failed: { icon: <XCircle className="size-3.5" />, cls: "text-destructive" },
    stopped: { icon: <Square className="size-3.5" />, cls: "text-warning" },
  }
  const m = map[status ?? ""] ?? { icon: <CircleDashed className="size-3.5" />, cls: "text-muted-foreground" }
  return <span className={cn("inline-flex items-center gap-1 text-xs font-medium", m.cls)}>{m.icon}{status ?? "—"}</span>
}

export function CardSkeleton({ rows = 3 }: { rows?: number }) {
  return (
    <Card>
      <CardHeader><Skeleton className="h-5 w-40" /></CardHeader>
      <CardContent className="space-y-2">{Array.from({ length: rows }, (_, i) => <Skeleton key={i} className="h-4 w-full" />)}</CardContent>
    </Card>
  )
}

export function PageHeader({ title, description, children }: { title: ReactNode; description?: ReactNode; children?: ReactNode }) {
  return (
    <div className="flex flex-wrap items-end justify-between gap-3">
      <div>
        <h1 className="text-xl font-semibold tracking-tight">{title}</h1>
        {description && <p className="text-sm text-muted-foreground">{description}</p>}
      </div>
      {children}
    </div>
  )
}

export function KV({ k, v, mono }: { k: ReactNode; v: ReactNode; mono?: boolean }) {
  return (
    <div className="flex items-baseline justify-between gap-3 border-b border-dashed py-1 text-sm last:border-0">
      <span className="text-muted-foreground">{k}</span>
      <span className={cn("tabular text-right", mono && "font-mono text-xs")}>{v ?? "—"}</span>
    </div>
  )
}

export { Badge }
