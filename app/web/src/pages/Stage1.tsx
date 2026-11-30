import { useSearchParams } from "react-router-dom"
import { PageHeader } from "@/components/common"
import { DataTab } from "@/components/stage1/DataTab"
import { EvaluateTab } from "@/components/stage1/EvaluateTab"
import { TrainTab } from "@/components/stage1/TrainTab"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { useStage1Runs } from "@/lib/api"

const TABS = ["data", "train", "evaluate"] as const
type Tab = (typeof TABS)[number]

/** Stage 1: patch data (steps 1–2), training of the PatchCNN, and its validation evaluation. State lives in the URL (?tab=…&run=…). */
export default function Stage1() {
  const [params, setParams] = useSearchParams()
  const raw = params.get("tab")
  const tab: Tab = TABS.includes(raw as Tab) ? (raw as Tab) : "data"
  const selected = params.get("run") ?? "stage1_final"
  const runs = useStage1Runs()
  const list = runs.data?.runs ?? []

  const set = (k: string, v: string) =>
    setParams((p) => {
      const n = new URLSearchParams(p)
      n.set(k, v)
      return n
    }, { replace: k === "run" })

  return (
    <>
      <PageHeader title="Stage 1" description="The PatchCNN: cohort and patches, training runs, and validation results." />
      <Tabs value={tab} onValueChange={(v) => set("tab", v)} className="gap-4">
        <TabsList>
          <TabsTrigger value="data">Data</TabsTrigger>
          <TabsTrigger value="train">Train</TabsTrigger>
          <TabsTrigger value="evaluate">Evaluate</TabsTrigger>
        </TabsList>
        <TabsContent value="data"><DataTab /></TabsContent>
        <TabsContent value="train">
          <TrainTab runs={list} loading={runs.isLoading} selected={selected} onSelect={(id) => set("run", id)} />
        </TabsContent>
        <TabsContent value="evaluate">
          <EvaluateTab runs={list} loading={runs.isLoading} selected={selected} onSelect={(id) => set("run", id)} />
        </TabsContent>
      </Tabs>
    </>
  )
}
