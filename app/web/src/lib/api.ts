import { useMutation, useQuery, useQueryClient, type UseQueryOptions } from "@tanstack/react-query"
import type {
  JobMeta, PatientDetail, PatientsResponse, RegistryRow, Stage1Data, Stage1Run, Stage1RunDetail, Status,
} from "./types"

export class ApiError extends Error {
  status: number
  detail: unknown
  constructor(status: number, detail: unknown) {
    super(typeof detail === "string" ? detail : (detail as { message?: string })?.message ?? `HTTP ${status}`)
    this.status = status
    this.detail = detail
  }
}

export async function api<T>(path: string, init?: RequestInit & { json?: unknown }): Promise<T> {
  const { json, ...rest } = init ?? {}
  const res = await fetch(`/api${path}`, {
    ...rest,
    headers: { ...(json !== undefined ? { "content-type": "application/json" } : {}), ...rest.headers },
    body: json !== undefined ? JSON.stringify(json) : rest.body,
  })
  if (!res.ok) {
    let detail: unknown = res.statusText
    try {
      detail = (await res.json()).detail
    } catch { /* not JSON */ }
    throw new ApiError(res.status, detail)
  }
  return res.json() as Promise<T>
}

/** useQuery with the API path as key. */
export function useApi<T>(path: string | null, opts?: Partial<UseQueryOptions<T>>) {
  return useQuery<T>({
    queryKey: [path],
    queryFn: () => api<T>(path!),
    enabled: path !== null,
    ...opts,
  })
}

export const useStatus = () => useApi<Status>("/status", { refetchInterval: 5000 })

export function usePatients() {
  return useQuery({
    queryKey: ["/patients"],
    staleTime: 5 * 60_000,
    queryFn: async () => {
      const r = await api<PatientsResponse>("/patients")
      return r.rows.map((row) => Object.fromEntries(r.columns.map((c, i) => [c, row[i]])) as unknown as RegistryRow)
    },
  })
}

export const usePatient = (pid: number | null) => useApi<PatientDetail>(pid === null ? null : `/patients/${pid}`)
export const useStage1Runs = () => useApi<{ runs: Stage1Run[] }>("/stage1/runs", { refetchInterval: 10_000 })
export const useStage1Run = (id: string | null) =>
  useApi<Stage1RunDetail>(id ? `/stage1/runs/${id}` : null, { refetchInterval: (q) => (q.state.data?.run?.status === "running" ? 4000 : false) })
export const useStage1Data = () => useApi<Stage1Data>("/stage1/data", { refetchInterval: 15_000 })

export interface StartJob {
  type: string
  args?: Record<string, unknown>
  env?: Record<string, unknown>
  queue?: boolean
}

/** Start a job. On 409 (lane busy) the error has status 409: offer "queue" and call again with queue: true. */
export function useStartJob() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (job: StartJob) => api<{ job_id: string; status: string }>("/jobs", { method: "POST", json: job }),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["/status"] })
      qc.invalidateQueries({ queryKey: ["/jobs"] })
    },
  })
}

export function useStopJob() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (id: string) => api(`/jobs/${id}/stop`, { method: "POST" }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["/status"] }),
  })
}

export const useJobs = (type?: string, limit = 50) =>
  useApi<{ jobs: JobMeta[]; lanes: Status["lanes"] }>(`/jobs?limit=${limit}${type ? `&type=${type}` : ""}`, { refetchInterval: 4000 })

export const img = {
  patch: (file: string, axis = 0, size = 160) => `/api/img/patch/${file}?axis=${axis}&size=${size}`,
  track: (file: string, axis = 0, size = 160) => `/api/img/track/${file}?axis=${axis}&size=${size}`,
  preview: (name: string) => `/api/img/preview/${name}`,
  gradcam: (run: string, i: number, v?: string | number) => `/api/img/gradcam/${run}/${i}${v ? `?v=${v}` : ""}`,
  check: (name: string, v?: string | number) => `/api/img/check/${name}${v ? `?v=${v}` : ""}`,
  b64: (data: string) => `data:image/png;base64,${data}`,
}
