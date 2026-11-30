// Fixed semantic colours, the same as in the paper. Use these everywhere; never rainbow / jet.

export const KIND = { cancer: "#2a78d6", benign: "#eb6834", random: "#1baf7a" } as const
export const CONTROL = "#8a8a8a" // "no cancer" / benign grey in Stage 2 plots

export const ARCH = {
  data: { fg: "var(--data-node)", bg: "var(--data-node-bg)" },
  frozen: { fg: "#534AB7", bg: "#EEEDFE" }, // frozen Stage 1 parts (encoder, embedding)
  trained: { fg: "#0F6E56", bg: "#E1F5EE" }, // trained Stage 2 parts (GRU, tracker)
} as const

export const SERIES = {
  current: "var(--foreground)",
  previous: "#a3a3a3", // the previous run, overlaid in grey
  tracker: "#0F6E56",
  stage1: "#534AB7",
  trend: "#8a8a8a",
} as const

export const SPLIT_STYLE: Record<string, string> = {
  train: "bg-amber-100 text-amber-900 dark:bg-amber-950 dark:text-amber-200",
  val: "bg-sky-100 text-sky-900 dark:bg-sky-950 dark:text-sky-200",
  test: "bg-violet-100 text-violet-900 dark:bg-violet-950 dark:text-violet-200",
  "—": "bg-muted text-muted-foreground",
}

/** Grad-CAM / heat: single-hue orange alpha ramp. */
export const HEAT = "#eb6834"
