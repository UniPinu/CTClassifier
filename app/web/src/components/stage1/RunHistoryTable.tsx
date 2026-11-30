import { useMutation, useQueryClient } from "@tanstack/react-query"
import { Loader2, Snowflake } from "lucide-react"
import { useState } from "react"
import { Badge, StatusPill } from "@/components/common"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { api } from "@/lib/api"
import { auc, duration, num } from "@/lib/format"
import type { Stage1Run } from "@/lib/types"
import { cn } from "@/lib/utils"
import { byDate, runLabel } from "./shared"

function settings(r: Stage1Run): string {
  const e = r.env ?? {}
  const parts: string[] = []
  const ep = e.P5_EPOCHS ?? r.epochs
  if (ep !== undefined && ep !== null) parts.push(`${ep} ep`)
  if (e.P5_LEARNING_RATE) parts.push(`lr ${e.P5_LEARNING_RATE}`)
  if (e.P5_BATCH_SIZE) parts.push(`bs ${e.P5_BATCH_SIZE}`)
  if (e.P5_SEED) parts.push(`seed ${e.P5_SEED}`)
  return parts.join(" · ") || "—"
}

const SOURCE: Record<string, string> = { frozen: "frozen", dashboard: "dashboard", app: "app" }

/** Every Stage 1 training run, newest first. Row click selects it. */
export function RunHistoryTable({ runs, selected, onSelect }: { runs: Stage1Run[]; selected: string | null; onSelect: (id: string) => void }) {
  const rows = byDate(runs).reverse()
  return (
    <Table>
      <TableHeader>
        <TableRow>
          <TableHead>Run</TableHead>
          <TableHead>Settings</TableHead>
          <TableHead className="text-right">Train patches (cancer)</TableHead>
          <TableHead className="text-right">Best val AUC</TableHead>
          <TableHead className="text-right">Last-10 mean</TableHead>
          <TableHead className="text-right">Duration</TableHead>
          <TableHead>Status</TableHead>
        </TableRow>
      </TableHeader>
      <TableBody>
        {rows.map((r) => (
          <TableRow key={r.id} onClick={() => onSelect(r.id)} data-state={r.id === selected ? "selected" : undefined}
            className={cn("cursor-pointer", r.id === selected && "bg-muted")}>
            <TableCell>
              <div className="flex items-center gap-1.5 font-medium">
                {runLabel(r)}
                <Badge variant="outline" className="h-4 px-1 text-[10px]">{SOURCE[r.source] ?? r.source}</Badge>
              </div>
              <div className="tabular text-[11px] text-muted-foreground">{r.date ?? "—"}</div>
            </TableCell>
            <TableCell className="tabular text-xs">{settings(r)}</TableCell>
            <TableCell className="tabular text-right">{num(r.n_train)} <span className="text-muted-foreground">({num(r.n_train_cancer)})</span></TableCell>
            <TableCell className="tabular text-right font-medium">{auc(r.best_val_auc)}</TableCell>
            <TableCell className="tabular text-right">{auc(r.last10)}</TableCell>
            <TableCell className="tabular text-right">{r.minutes !== null && r.minutes !== undefined ? duration(r.minutes * 60) : "—"}</TableCell>
            <TableCell><StatusPill status={r.status ?? "done"} /></TableCell>
          </TableRow>
        ))}
      </TableBody>
    </Table>
  )
}

/** "Freeze as Stage 1 final": copies the run's best.pt to models/stage1_final.pt after a confirmation naming the run. */
export function FreezeButton({ run }: { run: Stage1Run | undefined }) {
  const [open, setOpen] = useState(false)
  const qc = useQueryClient()
  const freeze = useMutation({
    mutationFn: (id: string) => api<{ ok: boolean; frozen: string }>(`/stage1/freeze/${id}`, { method: "POST" }),
    onSuccess: () => {
      setOpen(false)
      qc.invalidateQueries()
    },
  })
  const disabled = !run || run.source === "frozen" || run.status !== "done" || !run.has_weights
  const why = !run ? "Select a run" : run.source === "frozen" ? "Already the frozen model" : run.status !== "done" ? "Run not finished" : !run.has_weights ? "No best.pt for this run" : undefined
  return (
    <>
      <Button size="sm" variant="outline" disabled={disabled} title={why} onClick={() => { freeze.reset(); setOpen(true) }}>
        <Snowflake /> Freeze as Stage 1 final
      </Button>
      <Dialog open={open} onOpenChange={setOpen}>
        <DialogContent>
          <DialogHeader>
            <DialogTitle>Freeze {run ? runLabel(run) : ""} as Stage 1 final?</DialogTitle>
            <DialogDescription>
              This copies <span className="font-mono text-xs break-all">{run?.weights ?? run?.id}</span> to{" "}
              <span className="font-mono text-xs">models/stage1_final.pt</span>. The current frozen model is backed up first, and its cached
              metrics and Grad-CAM are cleared. Stage 2 embeddings made with the old model become stale.
            </DialogDescription>
          </DialogHeader>
          {run && (
            <div className="tabular rounded-md border p-3 text-sm">
              <div className="font-mono text-xs">{run.id}</div>
              <div>best val AUC {auc(run.best_val_auc)} · last-10 mean {auc(run.last10)} · {num(run.n_train)} train patches</div>
            </div>
          )}
          {freeze.error && <p className="text-sm text-destructive">{freeze.error.message}</p>}
          <DialogFooter>
            <Button variant="outline" onClick={() => setOpen(false)}>Cancel</Button>
            <Button onClick={() => run && freeze.mutate(run.id)} disabled={freeze.isPending}>
              {freeze.isPending ? <Loader2 className="animate-spin" /> : <Snowflake />} Freeze {run?.id}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </>
  )
}
