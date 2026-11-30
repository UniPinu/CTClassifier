// API contracts. Mirrors app/server (schemas.py + the dicts assembled in main.py / patient.py / engine.py).

export type Split = "train" | "val" | "test" | "—"
export type Kind = "cancer" | "benign" | "random"
export type JobStatus = "queued" | "running" | "done" | "failed" | "stopped"
export type Lane = "data" | "compute"

// ---------- status / overview ----------
export interface StepStatus {
  key: string
  label: string
  file: string
  exists: boolean
  updated: string | null
  page: string
}
export interface LaneState {
  running: string | null
  type: string | null
  queue: string[]
}
export interface AucCi {
  auc: number | null
  lo: number | null
  hi: number | null
  n?: number
  n_cancer?: number
  spec90?: number | null
}
export interface Status {
  steps: StepStatus[]
  disk: { used_gb: number; max_gb: number; free_gb: number }
  lanes: Record<Lane, LaneState>
  headline: {
    stage1?: AucCi & { split: string; source: string }
    stage2?: { setting: string; diff: number; lo: number; hi: number; split: string }
  }
  counts: { total: number; stage1_valid: number; stage2_valid: number; cohort: number }
  recent: JobMeta[]
  eyecheck: Partial<Record<Kind, { hit_rate: number | null; n: number; updated: string }>>
}

// ---------- jobs ----------
export interface JobMeta {
  id: string
  type: string
  lane: Lane
  status: JobStatus
  args: Record<string, unknown>
  env: Record<string, string>
  start: string | null
  end: string | null
  start_ts?: number | null
  end_ts?: number | null
  seconds: number | null
  progress: Record<string, number | string>
  metrics: Record<string, unknown>
  curve?: CurvePoint[]
  artifacts?: string[]
  returncode?: number | null
  error?: string
}
export interface CurvePoint {
  epoch: number
  train_loss?: number
  val_loss?: number
  val_auc?: number
}

// ---------- patients ----------
export interface RegistryRow {
  pid: number
  n_screens: number
  years: string // "T0 T1 T2"
  cancer: boolean
  dx_year: number | null
  dx_days: number | null
  sybil_years: string
  n_records: number
  record_years: string
  cohort_role: "case" | "control" | "—"
  split: Split
  n_patches: number
  n_tracks: number
  anchor_year: number | null
  stage1_valid: boolean
  stage2_valid: boolean
  seen_in_training: boolean
  score: number | null // latest tracker score (sigmoid), if any
}
export interface PatientsResponse {
  columns: (keyof RegistryRow)[]
  rows: unknown[][]
}
export interface Outcome {
  cancer: boolean
  can_scr: number | null
  dx_year: number | null
  dx_days: number | null
  days_after_last_screen: number | null
  scr_days: (number | null)[]
  lobes: string[]
  lobe_codes: number[]
  topography: string | null
  histology: string | null
  stage: string | null
  lesion_size: number | null
  canc_free_days: number | null
  age: number | null
  gender: string | null
  n_cancers: number
  cancers: Record<string, unknown>[]
}
export interface TimelineScreen {
  study_yr: number
  n_series: number
  n_usable: number
  series: {
    uid: string
    thickness: number | null
    slices: number | null
    size_mb: number | null
    kernel: string | null
    manufacturer: string | null
    model: string | null
    pixel_mm: number | null
  } | null
  n_records: number
  box: boolean
  box_slices: number
  box_count: number
}
export interface Nodule {
  study_yr: number
  num: number
  slice: number
  lobe: string | null
  lobe_code: number | null
  long_mm: number | null
  perp_mm: number | null
  margins: string | null
  density: string | null
  preexisting: string | null
  growth: string | null
  density_change: string | null
  visible_days: number | null
  found_after_comparison: boolean
}
export interface BoxSummary {
  study_yr: number
  series?: string
  n_slices: number | null
  n_boxes?: number
  max_extent_frac?: number
}
export interface PatchInfo {
  file: string
  study_yr: number
  kind: Kind
  label: number
  size_mm: number
  z: number
  y: number
  x: number
  split: Split
  score: number | null
  exists: boolean
}
export interface TrackCube {
  study_yr: number
  source: "known" | "aligned"
  match: number | null
  edge: boolean
  nearest_mm: number | null
  file: string
  exists: boolean
  score?: number | null
  z?: number
  y?: number
  x?: number
}
export interface TrackInfo {
  track_id: string
  pid?: number
  label: number
  anchor_yr: number
  split: Split
  cubes: TrackCube[]
  tracker?: Record<string, number> // setting -> tracker score
}
export interface PatientDetail {
  registry: RegistryRow
  outcome: Outcome
  timeline: TimelineScreen[]
  nodules: Nodule[]
  boxes: BoxSummary[]
  patches: PatchInfo[]
  tracks: TrackInfo[]
  previews: string[]
}

// ---------- Stage 1 ----------
export interface Stage1Run {
  id: string // "stage1_final" | "legacy-<ts>" | "<ts>-train1"
  source: "frozen" | "dashboard" | "app"
  weights?: string
  date: string | null
  status?: JobStatus | "done"
  env?: Record<string, string>
  epochs: number | null
  n_train: number | null
  n_train_cancer: number | null
  best_val_auc: number | null
  last10: number | null
  minutes?: number | null
  scans_done?: number
  centre?: number | null
  has_weights?: boolean
  has_metrics?: boolean
  has_gradcam?: boolean
}
export type MetricGroup =
  | "all" | "vs_benign" | "vs_random" | "newest_vs_benign" | "precursor_vs_benign"
  | "solid_vs_benign" | "subsolid_vs_benign"
export interface Metrics {
  split: "val" | "test"
  n: number
  n_cancer: number
  run?: string
  last10?: number | null
  groups: Record<MetricGroup, AucCi & { n: number; n_cancer: number; spec90: number | null }>
  roc: Partial<Record<"all" | "vs_benign" | "vs_random", { fpr: number; tpr: number }[]>>
  hist: Record<Kind, number[]>
  bins: number[]
}
export interface GradcamResult {
  run: string
  tiles: { i: number; file: string; score: number; centre: number }[]
  centre_mean: number
}
export interface Stage1RunDetail {
  run: Stage1Run | null
  curve: CurvePoint[]
  metrics: Metrics | null
  gradcam: GradcamResult | null
}
export interface Stage1Data {
  step1: {
    updated: string | null
    splits: Record<string, { cases: number; controls: number }>
    patients: number
    scans?: number
    annotated?: number
  } | null
  step2: {
    done: number
    total: number | null
    patches: number
    patients: number
    by_split: Record<string, Partial<Record<Kind, number>>>
    by_kind: Partial<Record<Kind, number>>
    failures: Record<string, number>
    n_failures: number
    updated: string | null
    running: string | null
    density: Partial<Record<Kind, { median_hu: number; solid_share: number; n: number; values: number[] }>>
    files_present: boolean
  } | null
  disk_gb: number
  max_gb: number
  eyecheck: Status["eyecheck"]
}
export interface EyeCheckSample {
  kind: Kind
  tiles: { file: string; pid: number; study_yr: number; size_mm: number; split: Split }[]
  saved: { marks: Record<string, boolean>; hit_rate?: number | null; n?: number; hits?: number; updated?: string }
}

// ---------- Stage 2 ----------
export interface AlignStats { n: number; median_mm?: number; within_10?: number; within_15?: number }
export interface TracksSummary {
  exists: boolean
  summary: {
    patients: number
    tracks: number
    cubes: number
    by_length: Record<"0" | "1", Record<string, number>> // label -> n screenings -> tracks
    by_split: Record<string, Record<string, number>>
    alignment: Record<"cancer" | "benign", Record<"all" | "1y" | "2y", AlignStats>>
    source: Record<"0" | "1", Partial<Record<"known" | "aligned", number>>>
    match?: { quantiles: Record<string, number>; hist: number[]; edge_rate: number }
    nearest_hist: { bins: number[]; counts: number[]; median: number | null; within_10: number | null; within_15: number | null; n: number }
  } | null
  check: Record<string, unknown> | null // checks/stage2_check.json (same_crop: [same, n])
  done: number
  total: number | null
  disk_gb: number
  max_gb: number
  running: string | null
  grids: { cancer: boolean; benign: boolean }
  check_updated?: number | null
}
export interface TrackPage {
  total: number
  page: number
  per_page: number
  tracks: (TrackInfo & { pid: number })[]
}
export interface EmbeddingsSummary {
  exists: boolean
  updated: string | null
  n: number
  stale: boolean
  ref: [number, number, number] | null // AUC, lo, hi on val patches (cancer vs benign)
  anchor: [number, number, number] | null // same on val anchor cubes
}
export interface HeadroomRow { years_before: number; n_cancer: number; n_benign: number; auc?: number; lo?: number; hi?: number }
export interface ExplorerData {
  points: { x: number; y: number; label: number; pid: number; yr: number; track_id: string; split: Split }[]
  paths: { track_id: string; label: number; pid: number; points: { x: number; y: number; yr: number }[] }[]
}
export interface Stage2Result {
  time: string
  setting: string
  split: "val" | "test"
  scans: number
  early: boolean
  plain: boolean
  seed: number
  n_train: number
  n_train_cancer: number
  n_eval: number
  n_eval_cancer: number
  best_epoch: number
  best_val_auc: number
  auc_tracker: number; auc_tracker_lo: number; auc_tracker_hi: number
  auc_stage1: number; auc_stage1_lo: number; auc_stage1_hi: number
  auc_trend: number; auc_trend_lo: number; auc_trend_hi: number
  auc_diff: number; auc_diff_lo: number; auc_diff_hi: number
  spec90_tracker: number; spec90_stage1: number; spec90_trend: number
  by_anchor: Record<string, { tracker: number; stage1: number; n: number; n_cancer: number }>
}
export interface MoverPoint { track_id: string; pid: number; label: number; anchor_yr: number; stage1: number; tracker: number; trend: number }

// ---------- Run & Test ----------
export type NodeStatus = "idle" | "running" | "done" | "failed"
export type NodeValues = Record<string, number | string | boolean | null>
export interface PlanTrack {
  id: string // "t0"
  track_id: string | null
  lobe: string | null
  size_mm: number | null
  label: number | null
  screenings: number[]
  source: string
}
export type RunEvent =
  | { type: "started"; run_id: string; pid: number; mode: "cached" | "live"; locate: "records" | "boxes" }
  | { type: "patient"; registry: RegistryRow }
  | { type: "plan"; screenings: number[]; anchor_year: number; tracks: PlanTrack[]; selected: string; provisional?: boolean }
  | {
      type: "node"
      id: string // "t0/scan:T2", "t0/walk:T2->T1", "t0/anchor", "t0/stage1", ...
      status: "running" | "done" | "failed"
      values?: NodeValues
      images?: Record<string, string> // base64 PNG
      vector?: number[]
      z?: number[]
      r?: number[]
      per_year?: { yr: number; score: number }[]
      details?: Outcome
    }
  | { type: "notice"; message: string }
  | { type: "error"; node?: string; message: string }
  | { type: "finished"; seconds: number }

export interface TestSetting {
  setting: string
  locked: boolean
  lock: { setting: string; sha256: string | null; date: string; job: string; result: unknown; history: unknown[] } | null
  result: (Metrics | Stage2Result) | null
  weights_exist: boolean
  running: string | null
}
