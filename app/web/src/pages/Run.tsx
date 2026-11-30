import { Dices, Play, Square } from "lucide-react"
import { useEffect, useMemo, useReducer, useRef, useState } from "react"
import { Link, useSearchParams } from "react-router-dom"
import { LabelBadge, PageHeader, Section, SeenInTraining, SplitBadge } from "@/components/common"
import { EventLog } from "@/components/flow/EventLog"
import { NodeInspector } from "@/components/flow/NodeInspector"
import { PipelineFlow } from "@/components/flow/PipelineFlow"
import { initialRun, reduce } from "@/components/flow/runState"
import { Stepper } from "@/components/flow/Stepper"
import { PatientPicker } from "@/components/run/PatientPicker"
import { TestPanel } from "@/components/run/TestPanel"
import { Button } from "@/components/ui/button"
import { Label } from "@/components/ui/label"
import { RadioGroup, RadioGroupItem } from "@/components/ui/radio-group"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Switch } from "@/components/ui/switch"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { usePatients } from "@/lib/api"
import { openRunStream } from "@/lib/sse"

function useNarrow(px = 900) {
  const [narrow, setNarrow] = useState(() => window.matchMedia(`(max-width: ${px - 1}px)`).matches)
  useEffect(() => {
    const m = window.matchMedia(`(max-width: ${px - 1}px)`)
    const f = () => setNarrow(m.matches)
    m.addEventListener("change", f)
    return () => m.removeEventListener("change", f)
  }, [px])
  return narrow
}

function Choice({ value, onChange, options, disabled }: { value: string; onChange: (v: string) => void; options: [string, string][]; disabled?: boolean }) {
  return (
    <RadioGroup value={value} onValueChange={onChange} className="flex gap-3" disabled={disabled}>
      {options.map(([v, label]) => (
        <div key={v} className="flex items-center gap-1.5">
          <RadioGroupItem value={v} id={`opt-${v}`} />
          <Label htmlFor={`opt-${v}`} className="text-sm font-normal">{label}</Label>
        </div>
      ))}
    </RadioGroup>
  )
}

function RunOnPatient() {
  const [params, setParams] = useSearchParams()
  const { data: all } = usePatients()
  const valid = useMemo(() => (all ?? []).filter((p) => p.stage2_valid), [all])
  const pid = params.get("pid") ? Number(params.get("pid")) : null
  const [mode, setMode] = useState<"cached" | "live">("cached")
  const [locate, setLocate] = useState<"records" | "boxes">("records")
  const [hideOutcome, setHideOutcome] = useState(true)
  const [run, dispatch] = useReducer(reduce, initialRun)
  const [selected, setSelected] = useState<string | null>(null)
  const stopRef = useRef<(() => void) | null>(null)
  const narrow = useNarrow()

  useEffect(() => () => stopRef.current?.(), [])
  const patient = (all ?? []).find((p) => p.pid === pid) ?? null

  const start = (m: "cached" | "live" = mode) => {
    if (pid === null) return
    stopRef.current?.()
    dispatch({ type: "reset" })
    setSelected(null)
    stopRef.current = openRunStream({ pid, mode: m, locate }, (e) => dispatch(e), () => dispatch({ type: "ended" }))
  }
  const stop = () => {
    stopRef.current?.()
    stopRef.current = null
    dispatch({ type: "ended" })
  }
  // ?autorun=1 starts the run as soon as the patient list has loaded (shareable "run this patient" links)
  const autorun = params.get("autorun") === "1"
  const autoStarted = useRef(false)
  useEffect(() => {
    if (autorun && pid !== null && all && !autoStarted.current) {
      autoStarted.current = true
      const m = params.get("mode") === "live" ? "live" : "cached"
      setMode(m)
      start(m)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [autorun, pid, all])

  const randomTest = () => {
    const pool = valid.filter((p) => p.split === "test" && (mode === "live" || p.n_tracks > 0))
    if (!pool.length) return
    const p = pool[Math.floor(Math.random() * pool.length)]
    setParams({ pid: String(p.pid) })
  }

  const track = run.tracks.find((t) => t.id === run.selected) ?? run.tracks[0]
  const hidden = hideOutcome && run.running
  const labelHidden = hideOutcome && (run.running || run.runId === null)
  const fullSel = selected && track ? `${track.id}/${selected}` : null

  return (
    <div className="space-y-4">
      <Section title="Run the whole pipeline on one patient" contentClassName="space-y-3">
        <div className="flex flex-wrap items-center gap-x-6 gap-y-3">
          <div className="flex flex-wrap items-center gap-2">
            <Label className="text-sm">Patient</Label>
            <PatientPicker patients={valid} value={pid} onChange={(p) => setParams({ pid: String(p) })} hideLabel={labelHidden} />
            <Button size="sm" variant="ghost" onClick={randomTest} title="Random patient from the test split"><Dices /> Random test patient</Button>
            {patient && (
              <span className="flex items-center gap-2">
                <LabelBadge cancer={patient.cancer} role={patient.cohort_role} hidden={labelHidden} />
                <SplitBadge split={patient.split} />
                <SeenInTraining seen={patient.seen_in_training} />
                <Link to={`/patients/${patient.pid}`} className="text-xs text-muted-foreground underline">details</Link>
              </span>
            )}
          </div>
          {run.tracks.length > 1 && (
            <div className="flex items-center gap-2">
              <Label className="text-sm">Track</Label>
              <Select value={run.selected ?? undefined} onValueChange={(v) => { dispatch({ type: "select", track: v }); setSelected(null) }}>
                <SelectTrigger size="sm" className="w-[220px]"><SelectValue /></SelectTrigger>
                <SelectContent>
                  {run.tracks.map((t) => (
                    <SelectItem key={t.id} value={t.id}>
                      {t.id} · {t.screenings.map((y) => `T${y}`).join(" ")}{t.lobe ? ` · ${t.lobe}` : ""}{t.size_mm ? ` · ${Math.round(t.size_mm)} mm` : ""}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
          )}
        </div>
        <div className="flex flex-wrap items-center gap-x-6 gap-y-3">
          <div className="flex items-center gap-2"><span className="text-sm text-muted-foreground">Mode</span>
            <Choice value={mode} onChange={(v) => setMode(v as "cached" | "live")} disabled={run.running} options={[["cached", "cached"], ["live", "live (downloads)"]]} /></div>
          <div className="flex items-center gap-2"><span className="text-sm text-muted-foreground">Locate lesions from</span>
            <Choice value={locate} onChange={(v) => setLocate(v as "records" | "boxes")} disabled={run.running} options={[["records", "trial records"], ["boxes", "Sybil boxes"]]} /></div>
          <div className="flex items-center gap-2">
            <Switch id="hide" checked={hideOutcome} onCheckedChange={setHideOutcome} />
            <Label htmlFor="hide" className="text-sm font-normal">Hide outcome until finished</Label>
          </div>
          <div className="ml-auto flex gap-2">
            <Button onClick={() => start()} disabled={pid === null || run.running}><Play /> Run</Button>
            <Button variant="outline" onClick={stop} disabled={!run.running}><Square /> Stop</Button>
          </div>
        </div>
        <p className="text-xs text-muted-foreground">
          <b>cached</b> reuses the step 4a cubes (seconds). <b>live</b> downloads every screening up to the anchor from IDC, one scan on disk at a time, and deletes the DICOM after reading.
          {run.seconds !== null && <> · finished in {run.seconds} s</>}
        </p>
      </Section>

      {!track ? (
        <div className="rounded-xl border border-dashed p-10 text-center text-sm text-muted-foreground">
          {run.running ? "Starting…" : pid === null ? "Pick a patient (or a random test patient) and press Run." : "Press Run to watch the pipeline fill in, box by box."}
          {run.error && <p className="mt-2 text-destructive">{run.error}</p>}
        </div>
      ) : (
        <div className="grid grid-cols-[minmax(0,1fr)] gap-4 lg:grid-cols-[minmax(0,1fr)_340px]">
          <div className="min-w-0">
            {narrow ? (
              <Stepper track={track} anchorYear={run.anchorYear} nodes={run.nodes} selected={selected} onSelect={setSelected}
                hideOutcome={hidden} cancer={run.registry?.cancer ?? null} />
            ) : (
              <PipelineFlow key={`${run.runId}-${track.id}-${track.screenings.join()}`} track={track} anchorYear={run.anchorYear} nodes={run.nodes}
                selected={selected} onSelect={setSelected} hideOutcome={hidden} cancer={run.registry?.cancer ?? null} />
            )}
            <div className="mt-2 flex flex-wrap gap-4 text-[11px] text-muted-foreground">
              <span><span className="mr-1 inline-block size-2.5 rounded-sm border border-data-node bg-data-node-bg" />data</span>
              <span><span className="mr-1 inline-block size-2.5 rounded-sm border border-frozen bg-frozen-bg" />frozen Stage 1</span>
              <span><span className="mr-1 inline-block size-2.5 rounded-sm border border-trained bg-trained-bg" />trained Stage 2</span>
              <span>dashed outline = idle · pulsing = running · filled = done</span>
            </div>
          </div>
          <div className="space-y-4">
            <Section title="Inspector" contentClassName="max-h-[60vh] overflow-auto">
              <NodeInspector local={selected} st={fullSel ? run.nodes[fullSel] : undefined} hideOutcome={hidden} />
            </Section>
            <Section title="Event log">
              <EventLog log={run.log} onSelect={(full) => {
                const [t, local] = full.split("/")
                if (t !== track.id && run.tracks.some((x) => x.id === t)) dispatch({ type: "select", track: t })
                setSelected(local)
              }} />
            </Section>
          </div>
        </div>
      )}
    </div>
  )
}

export default function Run() {
  const [params, setParams] = useSearchParams()
  const tab = params.get("tab") === "test" ? "test" : "run"
  return (
    <>
      <PageHeader title="Run & Test" description="Watch the full pipeline run on one patient, and evaluate the test split once." />
      <Tabs value={tab} onValueChange={(v) => {
        const next = new URLSearchParams(params)
        if (v === "test") next.set("tab", "test")
        else next.delete("tab")
        setParams(next)
      }}>
        <TabsList>
          <TabsTrigger value="run">Run on a patient</TabsTrigger>
          <TabsTrigger value="test">Final test evaluation</TabsTrigger>
        </TabsList>
        <TabsContent value="run" className="mt-4"><RunOnPatient /></TabsContent>
        <TabsContent value="test" className="mt-4"><TestPanel /></TabsContent>
      </Tabs>
    </>
  )
}
