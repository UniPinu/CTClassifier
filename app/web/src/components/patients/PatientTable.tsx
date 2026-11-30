import {
  createColumnHelper, flexRender, getCoreRowModel, getSortedRowModel, useReactTable,
  type SortingState, type VisibilityState,
} from "@tanstack/react-table"
import { useVirtualizer } from "@tanstack/react-virtual"
import { ArrowDown, ArrowUp, ChevronRight, Columns3 } from "lucide-react"
import { useCallback, useEffect, useMemo, useRef, useState, type KeyboardEvent, type RefObject } from "react"
import { Link } from "react-router-dom"
import { LabelBadge, SeenInTraining, SplitBadge } from "@/components/common"
import { Button } from "@/components/ui/button"
import {
  DropdownMenu, DropdownMenuCheckboxItem, DropdownMenuContent, DropdownMenuLabel, DropdownMenuSeparator, DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu"
import { years } from "@/lib/format"
import type { RegistryRow } from "@/lib/types"
import { cn } from "@/lib/utils"
import { ScoreText, ScreenChips } from "./bits"

const ROW_H = 36
const col = createColumnHelper<RegistryRow>()

const LABEL_ORDER = (r: RegistryRow) => (r.cancer ? 2 : r.cohort_role === "control" ? 1 : 0)
const SPLIT_ORDER: Record<string, number> = { train: 0, val: 1, test: 2, "—": 3 }
const dash = <span className="text-muted-foreground">—</span>

const columns = [
  col.accessor("pid", {
    header: "pid", size: 84, enableHiding: false,
    cell: (c) => <span className="font-mono text-xs">{c.getValue()}</span>,
  }),
  col.accessor(LABEL_ORDER, {
    id: "label", header: "label", size: 104,
    cell: (c) => <LabelBadge cancer={c.row.original.cancer} role={c.row.original.cohort_role} />,
  }),
  col.accessor((r) => SPLIT_ORDER[r.split] ?? 3, {
    id: "split", header: "split", size: 64,
    cell: (c) => <SplitBadge split={c.row.original.split} />,
  }),
  col.accessor("n_screens", {
    id: "screens", header: "screens", size: 112,
    cell: (c) => <ScreenChips on={c.row.original.years} />,
  }),
  col.accessor((r) => years(r.sybil_years).length, {
    id: "boxes", header: "boxes", size: 84,
    cell: (c) => c.row.original.sybil_years ? <span className="font-mono text-[11px]">{c.row.original.sybil_years}</span> : dash,
  }),
  col.accessor("n_records", {
    id: "records", header: "records", size: 72,
    cell: (c) => c.getValue() || dash,
  }),
  col.accessor("n_patches", {
    id: "patches", header: "patches", size: 72,
    cell: (c) => c.getValue() || dash,
  }),
  col.accessor("n_tracks", {
    id: "tracks", header: "tracks", size: 64,
    cell: (c) => c.getValue() || dash,
  }),
  col.accessor((r) => r.score ?? undefined, {
    id: "score", header: "tracker score", size: 96, sortUndefined: "last",
    cell: (c) => <ScoreText v={c.row.original.score} />,
  }),
  col.accessor("seen_in_training", {
    id: "seen", header: () => <span title="Seen in training">⚠</span>, size: 40,
    cell: (c) => <SeenInTraining seen={c.getValue()} compact />,
  }),
  col.display({
    id: "action", header: "", size: 108, enableHiding: false,
    cell: (c) => (
      <Link
        to={`/run?pid=${c.row.original.pid}`}
        onClick={(e) => e.stopPropagation()}
        className="inline-flex items-center rounded-md px-1.5 py-0.5 text-xs text-muted-foreground hover:bg-muted hover:text-foreground"
        title="Run pipeline on this patient"
        tabIndex={-1}
      >
        Run pipeline <ChevronRight className="size-3.5" />
      </Link>
    ),
  }),
]

const NUMERIC = new Set(["records", "patches", "tracks", "score"])
const COL_NAMES: Record<string, string> = {
  label: "label", split: "split", screens: "screenings", boxes: "boxes", records: "records",
  patches: "patches", tracks: "tracks", score: "tracker score", seen: "seen in training",
}

const VIS_KEY = "p5.patients.columns"
function loadVisibility(): VisibilityState {
  try {
    return JSON.parse(localStorage.getItem(VIS_KEY) ?? "{}") as VisibilityState
  } catch {
    return {}
  }
}

export const parseSort = (s: string): SortingState => (s ? [{ id: s.replace(/^-/, ""), desc: s.startsWith("-") }] : [])
export const formatSort = (s: SortingState) => (s[0] ? `${s[0].desc ? "-" : ""}${s[0].id}` : "")

export function ColumnToggle({ visibility, setVisibility }: { visibility: VisibilityState; setVisibility: (v: VisibilityState) => void }) {
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button size="sm" variant="outline" className="text-xs"><Columns3 /> Columns</Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end">
        <DropdownMenuLabel>Show columns</DropdownMenuLabel>
        <DropdownMenuSeparator />
        {Object.entries(COL_NAMES).map(([id, name]) => (
          <DropdownMenuCheckboxItem
            key={id}
            checked={visibility[id] !== false}
            onCheckedChange={(v) => setVisibility({ ...visibility, [id]: !!v })}
            onSelect={(e) => e.preventDefault()}
          >
            {name}
          </DropdownMenuCheckboxItem>
        ))}
      </DropdownMenuContent>
    </DropdownMenu>
  )
}

export function useColumnVisibility() {
  const [visibility, setVis] = useState<VisibilityState>(loadVisibility)
  const setVisibility = useCallback((v: VisibilityState) => {
    setVis(v)
    try {
      localStorage.setItem(VIS_KEY, JSON.stringify(v))
    } catch { /* storage unavailable */ }
  }, [])
  return { visibility, setVisibility }
}

/**
 * Virtualised, sortable registry table. ↑/↓ move the highlighted row, Enter opens it.
 * keyRef receives the key handler so the search box can drive the highlight too.
 */
export function PatientTable({ rows, sort, onSort, visibility, onOpen, keyRef, className }: {
  rows: RegistryRow[]
  sort: string
  onSort: (s: string) => void
  visibility: VisibilityState
  onOpen: (pid: number) => void
  keyRef?: RefObject<((e: KeyboardEvent) => void) | null>
  className?: string
}) {
  const sorting = useMemo(() => parseSort(sort), [sort])
  const table = useReactTable({
    data: rows,
    columns,
    state: { sorting, columnVisibility: visibility },
    onSortingChange: (u) => onSort(formatSort(typeof u === "function" ? u(sorting) : u)),
    getCoreRowModel: getCoreRowModel(),
    getSortedRowModel: getSortedRowModel(),
    enableSortingRemoval: true,
    sortDescFirst: false,
  })
  const model = table.getRowModel().rows
  const scrollRef = useRef<HTMLDivElement>(null)
  const virt = useVirtualizer({
    count: model.length,
    getScrollElement: () => scrollRef.current,
    estimateSize: () => ROW_H,
    overscan: 12,
  })
  const [active, setActive] = useState(-1)

  // a new filter / sort resets the highlight
  useEffect(() => setActive(-1), [rows, sort])

  const move = useCallback((to: number) => {
    if (!model.length) return
    const i = Math.max(0, Math.min(model.length - 1, to))
    setActive(i)
    virt.scrollToIndex(i, { align: "auto" })
  }, [model.length, virt])

  const onKey = useCallback((e: KeyboardEvent) => {
    const page = Math.max(1, Math.floor((scrollRef.current?.clientHeight ?? 400) / ROW_H) - 1)
    if (e.key === "ArrowDown") move(active + 1)
    else if (e.key === "ArrowUp") move(active - 1)
    else if (e.key === "PageDown") move(active + page)
    else if (e.key === "PageUp") move(active - page)
    else if (e.key === "Home" && e.currentTarget === scrollRef.current) move(0)
    else if (e.key === "End" && e.currentTarget === scrollRef.current) move(model.length - 1)
    else if (e.key === "Enter") {
      const r = model[active >= 0 ? active : model.length === 1 ? 0 : -1]
      if (r) onOpen(r.original.pid)
      else return
    } else return
    e.preventDefault()
  }, [active, model, move, onOpen])

  useEffect(() => {
    if (keyRef) keyRef.current = onKey
  }, [keyRef, onKey])

  const items = virt.getVirtualItems()
  const padTop = items.length ? items[0].start : 0
  const padBottom = items.length ? virt.getTotalSize() - items[items.length - 1].end : 0
  const visible = table.getVisibleLeafColumns()
  const width = visible.reduce((s, c) => s + c.getSize(), 0)

  return (
    <div
      ref={scrollRef}
      tabIndex={0}
      onKeyDown={onKey}
      role="grid"
      aria-rowcount={model.length}
      aria-label="Patients (↑/↓ to move, Enter to open)"
      className={cn("relative h-[calc(100dvh-19rem)] min-h-80 overflow-auto rounded-lg border [contain:inline-size] outline-none focus-visible:ring-3 focus-visible:ring-ring/50", className)}
    >
      <table className="w-full table-fixed border-collapse text-sm" style={{ minWidth: width }}>
        <colgroup>{visible.map((c) => <col key={c.id} style={{ width: c.getSize() }} />)}</colgroup>
        <thead className="sticky top-0 z-10 bg-card shadow-[inset_0_-1px_0_var(--border)]">
          {table.getHeaderGroups().map((hg) => (
            <tr key={hg.id}>
              {hg.headers.map((h) => {
                const s = h.column.getIsSorted()
                const can = h.column.getCanSort()
                return (
                  <th
                    key={h.id}
                    className={cn("h-9 px-2 text-left text-xs font-medium whitespace-nowrap text-muted-foreground", NUMERIC.has(h.id) && "text-right")}
                    aria-sort={s === "asc" ? "ascending" : s === "desc" ? "descending" : undefined}
                  >
                    {can ? (
                      <button
                        type="button"
                        tabIndex={-1}
                        onClick={h.column.getToggleSortingHandler()}
                        className={cn("inline-flex items-center gap-1 hover:text-foreground", s && "text-foreground")}
                      >
                        {flexRender(h.column.columnDef.header, h.getContext())}
                        {s === "asc" ? <ArrowUp className="size-3" /> : s === "desc" ? <ArrowDown className="size-3" /> : null}
                      </button>
                    ) : flexRender(h.column.columnDef.header, h.getContext())}
                  </th>
                )
              })}
            </tr>
          ))}
        </thead>
        <tbody>
          {padTop > 0 && <tr style={{ height: padTop }} aria-hidden />}
          {items.map((vi) => {
            const row = model[vi.index]
            const on = vi.index === active
            return (
              <tr
                key={row.id}
                data-index={vi.index}
                aria-selected={on}
                onClick={() => onOpen(row.original.pid)}
                onMouseMove={() => active !== vi.index && setActive(vi.index)}
                className={cn("cursor-pointer border-b border-border/60", on ? "bg-muted" : "hover:bg-muted/50")}
                style={{ height: ROW_H }}
              >
                {row.getVisibleCells().map((c) => (
                  <td key={c.id} className={cn("truncate px-2 tabular", NUMERIC.has(c.column.id) && "text-right")}>
                    {flexRender(c.column.columnDef.cell, c.getContext())}
                  </td>
                ))}
              </tr>
            )
          })}
          {padBottom > 0 && <tr style={{ height: padBottom }} aria-hidden />}
        </tbody>
      </table>
      {!model.length && (
        <div className="p-8 text-center text-sm text-muted-foreground">No patients match these filters.</div>
      )}
    </div>
  )
}
