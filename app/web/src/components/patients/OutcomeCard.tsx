import { KV, Section } from "@/components/common"
import { num } from "@/lib/format"
import type { Outcome } from "@/lib/types"

// nlst_prsn.can_scr: result of the screen associated with the first confirmed lung cancer
const CAN_SCR: Record<number, string> = {
  1: "after a positive screen", 2: "after a negative screen", 3: "after a missed screen", 4: "after the screening phase",
}

const days = (d: number | null | undefined) => (d === null || d === undefined ? "—" : `${num(d)} d`)

export function OutcomeCard({ o }: { o: Outcome }) {
  const lobes = o.lobes.length ? o.lobes.join(", ") : null
  return (
    <Section title="Outcome" description="nlst_prsn, nlst_canc">
      <div>
        <KV k="Lung cancer" v={<span className={o.cancer ? "font-medium" : undefined}>{o.cancer ? "yes" : "no"}</span>} />
        {o.cancer ? (
          <>
            <KV
              k="Diagnosed"
              v={o.dx_year !== null
                ? <>T{o.dx_year}{o.days_after_last_screen !== null && <> + {num(o.days_after_last_screen)} d</>}</>
                : "—"}
            />
            <KV k="Day of diagnosis" v={o.dx_days !== null ? `day ${num(o.dx_days)} after randomisation` : "—"} />
            {o.can_scr !== null && CAN_SCR[o.can_scr] && <KV k="Found" v={CAN_SCR[o.can_scr]} />}
            <KV k="Lobe" v={lobes ?? o.topography ?? "—"} />
            {lobes && o.topography && <KV k="Topography" v={o.topography} />}
            <KV k="Histology" v={o.histology ?? "—"} />
            <KV k="Stage" v={o.stage ?? "—"} />
            <KV k="Lesion size" v={o.lesion_size !== null ? `${num(o.lesion_size)} mm` : "—"} />
            {o.n_cancers > 1 && <KV k="Cancers recorded" v={o.n_cancers} />}
          </>
        ) : (
          <KV k="Last known cancer-free" v={o.canc_free_days !== null ? `day ${num(o.canc_free_days)}` : "—"} />
        )}
        <KV k="Screening days" v={o.scr_days.length ? o.scr_days.map((d, i) => `T${i} ${d === null ? "—" : num(d)}`).join(" · ") : "—"} />
        <KV k="Age, sex" v={[o.age !== null ? `${num(o.age)} y` : null, o.gender].filter(Boolean).join(", ") || "—"} />
        {!o.cancer && <KV k="Follow-up after last screen" v={followUp(o)} />}
      </div>
    </Section>
  )
}

function followUp(o: Outcome) {
  const last = [...o.scr_days].reverse().find((d) => d !== null && d !== undefined)
  if (o.canc_free_days === null || last === undefined || last === null) return "—"
  return days(o.canc_free_days - last)
}
