import { useQueryClient } from "@tanstack/react-query"
import { useEffect, useRef, useState } from "react"
import type { JobStatus, RunEvent } from "./types"

export interface JobStream {
  lines: string[]
  progress: Record<string, number | string>
  status: JobStatus | null
  /** every parsed progress event in order (epochs for training jobs) */
  history: Record<string, number | string>[]
}

/** Live log / progress / status of one job (SSE). Refetches status-dependent queries when it ends. */
export function useJobEvents(jobId: string | null, maxLines = 1000): JobStream {
  const [state, setState] = useState<JobStream>({ lines: [], progress: {}, status: null, history: [] })
  const qc = useQueryClient()
  useEffect(() => {
    setState({ lines: [], progress: {}, status: null, history: [] })
    if (!jobId) return
    const es = new EventSource(`/api/jobs/${jobId}/events`)
    let buf: string[] = []
    let hist: Record<string, number | string>[] = []
    let timer: number | null = null
    const flush = () => {
      timer = null
      const add = buf, h = hist
      buf = []
      hist = []
      setState((s) => ({ ...s, lines: [...s.lines, ...add].slice(-maxLines), history: [...s.history, ...h] }))
    }
    es.addEventListener("log", (e) => {
      buf.push((e as MessageEvent).data)
      if (timer === null) timer = window.setTimeout(flush, 120)
    })
    es.addEventListener("progress", (e) => {
      const p = JSON.parse((e as MessageEvent).data)
      if (Object.keys(p).length) hist.push(p)
      setState((s) => ({ ...s, progress: p }))
    })
    es.addEventListener("status", (e) => {
      const { status } = JSON.parse((e as MessageEvent).data)
      setState((s) => ({ ...s, status }))
      if (status === "done" || status === "failed" || status === "stopped") {
        flush()
        es.close()
        qc.invalidateQueries()
      }
    })
    es.onerror = () => { /* EventSource reconnects by itself */ }
    return () => {
      es.close()
      if (timer !== null) window.clearTimeout(timer)
    }
  }, [jobId, maxLines, qc])
  return state
}

/** Open the pipeline-run stream; calls onEvent for each RunEvent. Returns a stop function. */
export function openRunStream(
  params: { pid: number; mode: string; locate: string; track?: string | null; pace?: number },
  onEvent: (e: RunEvent) => void,
  onEnd: () => void,
): () => void {
  const q = new URLSearchParams({ pid: String(params.pid), mode: params.mode, locate: params.locate })
  if (params.track) q.set("track", params.track)
  if (params.pace !== undefined) q.set("pace", String(params.pace))
  const es = new EventSource(`/api/run/stream?${q}`)
  let ended = false
  const end = () => {
    if (ended) return
    ended = true
    es.close()
    onEnd()
  }
  es.addEventListener("run", (e) => {
    const ev = JSON.parse((e as MessageEvent).data) as RunEvent
    onEvent(ev)
    if (ev.type === "finished") end()
  })
  es.onerror = () => end()
  return end
}

/** Keeps a ref in sync with a value (for callbacks inside effects). */
export function useLatest<T>(value: T) {
  const ref = useRef(value)
  ref.current = value
  return ref
}
