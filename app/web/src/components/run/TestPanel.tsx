import { useQueryClient } from "@tanstack/react-query"
import { Lock, ShieldAlert } from "lucide-react"
import { useState } from "react"
import { RocChart } from "@/components/charts/charts"
import { AucText, CardSkeleton, KV, MetricCard, Section, SplitBadge } from "@/components/common"
import { JobCard } from "@/components/jobs/LogView"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { Input } from "@/components/ui/input"
import { api, ApiError, useApi } from "@/lib/api"
import { KIND } from "@/lib/colors"
import { auc, ci, pct, signed } from "@/lib/format"
import type { Metrics, Stage2Result, TestSetting } from "@/lib/types"

const CONFIRM = "I understand this invalidates the test set"
const NAMES: Record<string, string> = {
  stage1: "Stage 1 · frozen PatchCNN", k1: "Tracker k=1 (sanity)", k2: "Tracker k=2", k3: "Tracker k=3",
  k2_early: "Tracker k=2, early", k3_plain: "Tracker k=3, plain (no change input)",
}
const ORDER = ["stage1", "k2", "k3", "k2_early", "k1", "k3_plain"]

function Stage1Result({ m }: { m: Metrics }) {
  const g = m.groups
  return (
    <div className="space-y-3">
      <div className="grid gap-2 sm:grid-cols-3">
        {(["all", "vs_benign", "vs_random"] as const).map((k) => (
          <MetricCard key={k} title={`AUC ${k.replace("_", " ")}`} footer={`spec @ 90% sens ${pct(g[k]?.spec90)} · ${g[k]?.n_cancer} cancers`}>
            <AucText v={g[k]} split="test" />
          </MetricCard>
        ))}
      </div>
      <RocChart height={240} curves={[
        { name: "all", color: KIND.cancer, points: m.roc.all ?? [] },
        { name: "vs benign", color: KIND.benign, points: m.roc.vs_benign ?? [] },
        { name: "vs random", color: KIND.random, points: m.roc.vs_random ?? [] },
      ]} />
    </div>
  )
}

function Stage2ResultView({ r }: { r: Stage2Result }) {
  return (
    <div className="grid gap-2 sm:grid-cols-2">
      <div>
        <KV k="Tracker" v={<>{auc(r.auc_tracker)} <span className="text-muted-foreground">{ci(r.auc_tracker_lo, r.auc_tracker_hi)}</span></>} />
        <KV k="Stage 1 (newest)" v={<>{auc(r.auc_stage1)} <span className="text-muted-foreground">{ci(r.auc_stage1_lo, r.auc_stage1_hi)}</span></>} />
        <KV k="Score trend" v={<>{auc(r.auc_trend)} <span className="text-muted-foreground">{ci(r.auc_trend_lo, r.auc_trend_hi)}</span></>} />
      </div>
      <div>
        <KV k="Δ tracker − Stage 1" v={<b>{signed(r.auc_diff)} <span className="font-normal text-muted-foreground">[{signed(r.auc_diff_lo)}, {signed(r.auc_diff_hi)}]</span></b>} />
        <KV k="windows (cancers)" v={`${r.n_eval} (${r.n_eval_cancer})`} />
        <KV k="spec @ 90% sens: tracker / S1 / trend" v={`${pct(r.spec90_tracker)} / ${pct(r.spec90_stage1)} / ${pct(r.spec90_trend)}`} />
      </div>
    </div>
  )
}

function SettingCard({ s }: { s: TestSetting }) {
  const qc = useQueryClient()
  const [dialog, setDialog] = useState(false)
  const [typed, setTyped] = useState("")
  const [err, setErr] = useState<string | null>(null)
  const [jobId, setJobId] = useState<string | null>(s.running)
  const run = async () => {
    setErr(null)
    try {
      const r = await api<{ job_id: string }>(`/test/${s.setting}`, { method: "POST", json: { confirm: s.locked ? typed : null } })
      setJobId(r.job_id)
      setDialog(false)
      setTyped("")
      qc.invalidateQueries({ queryKey: ["/test"] })
    } catch (e) {
      setErr(e instanceof ApiError ? e.message : String(e))
    }
  }
  const isStage1 = s.setting === "stage1"
  return (
    <Section
      title={<span className="flex items-center gap-2">{NAMES[s.setting] ?? s.setting} <SplitBadge split="test" /></span>}
      description={s.locked ? <span className="flex items-center gap-1 text-warning"><Lock className="size-3.5" /> Locked: test already run on {s.lock?.date}</span>
        : s.weights_exist ? "Not run yet. Run it once, after every decision is final." : "No weights yet: train this setting first."}
      action={
        <Button size="sm" variant={s.locked ? "outline" : "default"} disabled={!s.weights_exist || !!jobId && !s.locked} onClick={() => setDialog(true)}>
          {s.locked ? <><ShieldAlert /> Re-run…</> : "Run test once"}
        </Button>
      }
    >
      {jobId && <JobCard jobId={jobId} title={`test ${s.setting}`} logClassName="h-40" className="mb-3" />}
      {s.result ? (isStage1 ? <Stage1Result m={s.result as Metrics} /> : <Stage2ResultView r={s.result as Stage2Result} />)
        : !jobId && <p className="text-sm text-muted-foreground">No test result.</p>}
      {s.lock?.sha256 && <p className="mt-2 font-mono text-[10px] text-muted-foreground">weights sha256 {s.lock.sha256.slice(0, 16)}… · job {s.lock.job}</p>}
      <Dialog open={dialog} onOpenChange={setDialog}>
        <DialogContent>
          <DialogHeader>
            <DialogTitle>{s.locked ? "Re-run a locked test?" : `Run the test split for ${NAMES[s.setting] ?? s.setting}?`}</DialogTitle>
            <DialogDescription>
              {s.locked
                ? <>The test split was already used on {s.lock?.date}. Looking again turns it into a second validation set. Type <b>{CONFIRM}</b> to continue; the re-run is logged.</>
                : "The test split is evaluated once, after all decisions. The result is locked with the weights' SHA-256."}
            </DialogDescription>
          </DialogHeader>
          {s.locked && <Input value={typed} onChange={(e) => setTyped(e.target.value)} placeholder={CONFIRM} />}
          {err && <p className="text-xs text-destructive">{err}</p>}
          <DialogFooter>
            <Button variant="outline" onClick={() => setDialog(false)}>Cancel</Button>
            <Button variant={s.locked ? "destructive" : "default"} disabled={s.locked && typed.trim() !== CONFIRM} onClick={run}>Run on test</Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </Section>
  )
}

export function TestPanel() {
  const { data } = useApi<{ settings: Record<string, TestSetting> }>("/test", { refetchInterval: 8000 })
  if (!data) return <CardSkeleton rows={4} />
  return (
    <div className="space-y-4">
      <p className="text-sm text-muted-foreground">
        Final numbers. Each setting runs on the test split <b>once</b>; model selection is always on validation, also here.
      </p>
      {ORDER.filter((k) => data.settings[k]).map((k) => <SettingCard key={k} s={data.settings[k]} />)}
    </div>
  )
}
