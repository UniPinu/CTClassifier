import { Activity, Brain, ChevronDown, ChevronUp, FlaskConical, GitBranch, LayoutDashboard, Moon, Sun, Users, X } from "lucide-react"
import { useEffect, useState } from "react"
import { NavLink, Outlet, useLocation } from "react-router-dom"
import { Button } from "@/components/ui/button"
import { Progress } from "@/components/ui/progress"
import { useJobs, useStatus, useStopJob } from "@/lib/api"
import { useJobEvents } from "@/lib/sse"
import type { JobMeta } from "@/lib/types"
import { cn } from "@/lib/utils"
import { StatusPill } from "../common"
import { LogView } from "../jobs/LogView"

const NAV = [
  { to: "/", label: "Overview", icon: LayoutDashboard },
  { to: "/patients", label: "Patients", icon: Users },
  { to: "/stage1", label: "Stage 1", icon: Brain },
  { to: "/stage2", label: "Stage 2", icon: GitBranch },
  { to: "/run", label: "Run & Test", icon: FlaskConical },
]

function useTheme() {
  const [dark, setDark] = useState(() => {
    try {
      const saved = localStorage.getItem("p5-theme")
      if (saved) return saved === "dark"
    } catch { /* storage blocked */ }
    return window.matchMedia("(prefers-color-scheme: dark)").matches
  })
  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark)
    try { localStorage.setItem("p5-theme", dark ? "dark" : "light") } catch { /* ignore */ }
  }, [dark])
  return [dark, setDark] as const
}

function Sidebar({ onNavigate }: { onNavigate?: () => void }) {
  return (
    <nav className="flex flex-col gap-1 p-3">
      <div className="mb-4 flex items-center gap-2 px-2 pt-1">
        <Activity className="size-5" />
        <span className="font-semibold tracking-tight">P5 Studio</span>
      </div>
      {NAV.map(({ to, label, icon: Icon }) => (
        <NavLink
          key={to}
          to={to}
          end={to === "/"}
          onClick={onNavigate}
          className={({ isActive }) => cn(
            "flex items-center gap-2.5 rounded-md px-2.5 py-2 text-sm text-muted-foreground transition-colors hover:bg-accent hover:text-foreground",
            isActive && "bg-accent font-medium text-foreground",
          )}
        >
          <Icon className="size-4" />
          {label}
        </NavLink>
      ))}
    </nav>
  )
}

function DiskGauge() {
  const { data } = useStatus()
  if (!data) return null
  const { used_gb, max_gb } = data.disk
  const frac = used_gb / max_gb
  return (
    <div className="flex items-center gap-2 text-xs text-muted-foreground" title={`patches + track cubes on disk; free on drive: ${data.disk.free_gb.toFixed(0)} GB`}>
      <span className="hidden sm:inline">Disk</span>
      <Progress value={Math.min(100, frac * 100)} className={cn("h-2 w-24", frac > 0.9 && "[&>div]:bg-destructive")} />
      <span className="tabular">{used_gb.toFixed(1)} / {max_gb} GB</span>
    </div>
  )
}

function DockJob({ job }: { job: JobMeta }) {
  const [open, setOpen] = useState(false)
  const s = useJobEvents(open ? job.id : null, 300)
  const stop = useStopJob()
  const p = job.progress ?? {}
  const done = Number(p.done ?? p.epoch ?? NaN)
  const total = Number(p.total ?? NaN)
  const frac = Number.isFinite(done) && Number.isFinite(total) && total > 0 ? done / total : null
  return (
    <div className="rounded-lg border bg-card p-2.5 text-card-foreground shadow-sm">
      <div className="flex items-center justify-between gap-2">
        <div className="min-w-0">
          <div className="flex items-center gap-2 text-sm font-medium">{job.type} <StatusPill status={job.status} /></div>
          <div className="truncate font-mono text-[10px] text-muted-foreground">{job.id}</div>
        </div>
        <div className="flex items-center">
          <Button size="icon-sm" variant="ghost" onClick={() => setOpen((o) => !o)} aria-label="Toggle log">
            {open ? <ChevronDown /> : <ChevronUp />}
          </Button>
          <Button size="icon-sm" variant="ghost" onClick={() => stop.mutate(job.id)} aria-label="Stop job"><X /></Button>
        </div>
      </div>
      {frac !== null && <Progress value={frac * 100} className="mt-2 h-1" />}
      {job.progress && Object.keys(job.progress).length > 0 && (
        <div className="mt-1 truncate font-mono text-[10px] text-muted-foreground">
          {Object.entries(job.progress).slice(0, 5).map(([k, v]) => `${k} ${typeof v === "number" && !Number.isInteger(v) ? v.toFixed(3) : v}`).join(" · ")}
        </div>
      )}
      {open && <LogView lines={s.lines} className="mt-2 h-48" />}
    </div>
  )
}

/** Running + queued jobs, pinned bottom-right. */
function JobDock() {
  const { data } = useJobs(undefined, 30)
  const active = (data?.jobs ?? []).filter((j) => j.status === "running" || j.status === "queued")
  if (!active.length) return null
  return (
    <div className="fixed right-4 bottom-4 z-40 flex w-[min(380px,calc(100vw-2rem))] flex-col gap-2">
      {active.map((j) => <DockJob key={j.id} job={j} />)}
    </div>
  )
}

export function Layout() {
  const [dark, setDark] = useTheme()
  const [menu, setMenu] = useState(false)
  const loc = useLocation()
  useEffect(() => setMenu(false), [loc.pathname])
  return (
    <div className="flex min-h-svh bg-background">
      <aside className="sticky top-0 hidden h-svh w-52 shrink-0 border-r bg-sidebar md:block">
        <Sidebar />
      </aside>
      {menu && (
        <div className="fixed inset-0 z-50 md:hidden" onClick={() => setMenu(false)}>
          <aside className="h-full w-56 border-r bg-sidebar" onClick={(e) => e.stopPropagation()}><Sidebar onNavigate={() => setMenu(false)} /></aside>
        </div>
      )}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-30 flex h-12 items-center justify-between gap-3 border-b bg-background/90 px-4 backdrop-blur">
          <div className="flex items-center gap-2">
            <Button size="icon-sm" variant="ghost" className="md:hidden" onClick={() => setMenu(true)} aria-label="Menu"><LayoutDashboard /></Button>
            <span className="text-sm font-medium text-muted-foreground">P5 · NLST lung nodule pipeline</span>
          </div>
          <div className="flex items-center gap-3">
            <DiskGauge />
            <Button size="icon-sm" variant="ghost" onClick={() => setDark((d) => !d)} aria-label="Toggle dark mode">
              {dark ? <Sun /> : <Moon />}
            </Button>
          </div>
        </header>
        <main className="mx-auto w-full max-w-[1400px] flex-1 space-y-6 p-4 pb-24 md:p-6">
          <Outlet />
        </main>
      </div>
      <JobDock />
    </div>
  )
}
