import { years } from "@/lib/format"
import { cn } from "@/lib/utils"

/** T0 T1 T2 chips; filled = that screening has a usable series (or is in `on`). */
export function ScreenChips({ on, all = [0, 1, 2], className }: { on: string; all?: number[]; className?: string }) {
  const have = new Set(years(on))
  return (
    <span className={cn("inline-flex gap-0.5", className)}>
      {all.map((y) => {
        const t = `T${y}`
        const filled = have.has(t)
        return (
          <span
            key={t}
            title={filled ? `${t}: usable series` : `${t}: no usable series`}
            className={cn(
              "inline-flex h-4 min-w-6 items-center justify-center rounded-[4px] border px-1 font-mono text-[10px] leading-none",
              filled ? "border-foreground/70 bg-foreground/85 text-background" : "border-dashed border-muted-foreground/40 text-muted-foreground/60",
            )}
          >
            {t}
          </span>
        )
      })}
    </span>
  )
}

const LOBES: Record<string, string> = {
  RUL: "right upper", RML: "right middle", RLL: "right lower", LUL: "left upper", LLL: "left lower",
  LINGULA: "lingula", LING: "lingula", OTHER: "other",
}

/** NLST lobe abbreviation as words ("LUL" → "left upper"); already-worded values pass through. */
export function lobeWords(v: string | null | undefined): string {
  if (!v) return "—"
  return LOBES[v.toUpperCase()] ?? v
}

export const yrLabel = (y: number | null | undefined) => (y === null || y === undefined ? "—" : `T${y}`)

/** Small "score" tag: scores are never called probabilities. */
export function ScoreText({ v, className }: { v: number | null | undefined; className?: string }) {
  if (v === null || v === undefined) return <span className={cn("text-muted-foreground", className)}>—</span>
  return <span className={cn("tabular", className)}>{v.toFixed(2)}</span>
}
