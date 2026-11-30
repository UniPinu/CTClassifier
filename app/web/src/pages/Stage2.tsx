import { useSearchParams } from "react-router-dom"
import { PageHeader } from "@/components/common"
import { EmbeddingsTab } from "@/components/stage2/EmbeddingsTab"
import { TrackerTab } from "@/components/stage2/TrackerTab"
import { TracksTab } from "@/components/stage2/TracksTab"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"

const TABS = ["tracks", "embeddings", "tracker"] as const
type Tab = (typeof TABS)[number]

export default function Stage2() {
  const [params, setParams] = useSearchParams()
  const raw = params.get("tab")
  const tab: Tab = (TABS as readonly string[]).includes(raw ?? "") ? (raw as Tab) : "tracks"
  const setTab = (t: string) =>
    setParams((p) => {
      const n = new URLSearchParams(p)
      n.set("tab", t)
      return n
    }, { replace: true })

  return (
    <div className="space-y-4">
      <PageHeader
        title="Stage 2"
        description="Follow a lesion across screenings: build tracks (4a), embed them with the frozen Stage 1 encoder (4b), train the tracker (4c)."
      />
      <Tabs value={tab} onValueChange={setTab} className="gap-4">
        <TabsList className="w-full sm:w-fit">
          <TabsTrigger value="tracks">Tracks <span className="text-xs text-muted-foreground">4a</span></TabsTrigger>
          <TabsTrigger value="embeddings">Embeddings <span className="text-xs text-muted-foreground">4b</span></TabsTrigger>
          <TabsTrigger value="tracker">Tracker <span className="text-xs text-muted-foreground">4c</span></TabsTrigger>
        </TabsList>
        <TabsContent value="tracks"><TracksTab /></TabsContent>
        <TabsContent value="embeddings"><EmbeddingsTab /></TabsContent>
        <TabsContent value="tracker"><TrackerTab /></TabsContent>
      </Tabs>
    </div>
  )
}
