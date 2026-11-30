import { useCallback, useMemo, useRef, type KeyboardEvent } from "react"
import { useLocation, useNavigate, useSearchParams } from "react-router-dom"
import { PageHeader } from "@/components/common"
import { applyFilters, readFilters, writeFilters, type Filters } from "@/components/patients/filters"
import { PatientFilters } from "@/components/patients/PatientFilters"
import { ColumnToggle, PatientTable, useColumnVisibility } from "@/components/patients/PatientTable"
import { Card, CardContent } from "@/components/ui/card"
import { Skeleton } from "@/components/ui/skeleton"
import { usePatients } from "@/lib/api"
import { num } from "@/lib/format"

export default function Patients() {
  const { data, isLoading, error } = usePatients()
  const [params, setParams] = useSearchParams()
  const f = useMemo(() => readFilters(params), [params])
  const navigate = useNavigate()
  const location = useLocation()
  const { visibility, setVisibility } = useColumnVisibility()
  const keyRef = useRef<((e: KeyboardEvent) => void) | null>(null)

  const set = useCallback(
    (patch: Partial<Filters>) => setParams(writeFilters({ ...f, ...patch }), { replace: true }),
    [f, setParams],
  )
  const rows = useMemo(() => (data ? applyFilters(data, f) : []), [data, f])
  const open = useCallback(
    (pid: number) => navigate(`/patients/${pid}`, { state: { from: location.search } }),
    [navigate, location.search],
  )

  return (
    <>
      <PageHeader
        title="Patients"
        description="Every NLST CT participant. Stage 2 valid = usable for the full pipeline; Stage 1 valid = usable for single-scan scoring."
      />
      <Card>
        <CardContent className="space-y-3">
          <PatientFilters
            f={f}
            set={set}
            onSearchKey={(e) => {
              if (["ArrowDown", "ArrowUp", "Enter", "PageDown", "PageUp"].includes(e.key)) keyRef.current?.(e)
            }}
          />
          <div className="flex items-center justify-between gap-2 text-xs">
            <div className="tabular text-muted-foreground">
              {isLoading ? <Skeleton className="h-4 w-32" /> : (
                <><b className="font-medium text-foreground">{num(rows.length)}</b> of {num(data?.length ?? 0)} patients</>
              )}
            </div>
            <div className="flex items-center gap-2">
              <span className="hidden text-muted-foreground lg:inline">↑/↓ move · Enter opens</span>
              <ColumnToggle visibility={visibility} setVisibility={setVisibility} />
            </div>
          </div>
          {error ? (
            <p className="text-sm text-destructive">Could not load the registry: {(error as Error).message}</p>
          ) : isLoading ? (
            <div className="space-y-2 rounded-lg border p-3">
              {Array.from({ length: 12 }, (_, i) => <Skeleton key={i} className="h-6 w-full" />)}
            </div>
          ) : (
            <PatientTable
              rows={rows}
              sort={f.sort}
              onSort={(sort) => set({ sort })}
              visibility={visibility}
              onOpen={open}
              keyRef={keyRef}
            />
          )}
        </CardContent>
      </Card>
    </>
  )
}
