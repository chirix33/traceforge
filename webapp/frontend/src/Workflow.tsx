import { useCallback, useEffect, useRef, useState, type ComponentType, type ReactNode, type SVGProps } from 'react'
import { Link, useLocation, useNavigate, useParams } from 'react-router-dom'
import { motion, useReducedMotion } from 'motion/react'
import { BadgeCheck, BoxIso, Check, CloudUpload, Cpu, Eye, Hammer, ListSelect, Refresh, Trash, UserStar } from 'iconoir-react'
import { api, health, problemsOf, type Health, type JobEvent, type JobView, type Project } from './api'
import { Button, Dialog, Notice, Problems, Thinking } from './ui'
import { AdminControl } from './Admin'
import { Wordmark } from './Home'
import { BuildStep, DatasetStep, Gate1Step, Gate2Step, Gate3Step, ModelStep, PackageStep, ReadingStep } from './steps'

export type Ctx = {
  project: Project | null
  health: Health
  job: JobView
  by: string
  setBy: (v: string) => void
  past: boolean
  refresh: () => Promise<void>
  accept: (p: Project) => void
  run: <T>(work: () => Promise<T>) => Promise<T | undefined>
  busy: boolean
  go: (i: number) => void
  /** label of the button that returns from a past step to the current one */
  ahead: string
}

type Icon = ComponentType<SVGProps<SVGSVGElement>>
const STEPS: { key: string; title: string; short: string; line: string; icon: Icon; body: ComponentType<Ctx> }[] = [
  { key: 'data', title: 'Choose a dataset', short: 'Dataset', line: 'Bring your own files, or replay one of ours.', icon: CloudUpload, body: DatasetStep },
  { key: 'model', title: 'Choose which model to read with', short: 'Model', line: 'Nothing is sent before you agree to what and where.', icon: Cpu, body: ModelStep },
  { key: 'reading', title: 'Watch it read', short: 'Reading', line: 'The agent explains each step as it looks through the files.', icon: Eye, body: ReadingStep },
  { key: 'gate1', title: 'Confirm the reading', short: 'Gate 1', line: 'Check how the data was read. Only you can approve it.', icon: ListSelect, body: Gate1Step },
  { key: 'gate2', title: 'Choose the questions', short: 'Gate 2', line: 'See what the evidence supports, and accept its limits by name.', icon: BadgeCheck, body: Gate2Step },
  { key: 'build', title: 'Seal and build', short: 'Build', line: 'Answers are sealed first. Then questions are built.', icon: Hammer, body: BuildStep },
  { key: 'gate3', title: 'Expert review', short: 'Gate 3', line: 'A reviewer judges a sample against the source.', icon: UserStar, body: Gate3Step },
  { key: 'package', title: 'Your package', short: 'Package', line: 'Questions, sealed answers and every receipt.', icon: BoxIso, body: PackageStep },
]

const READING = STEPS.findIndex((s) => s.key === 'reading')

/** Where the project stands, from the run's own state. */
function stepOf(p: Project | null, job: JobView): number {
  if (!p) return 0
  const running = job !== null
  if (!p.state) return running && job?.kind === 'read' ? 2 : p.reading && p.interrupted ? 2 : 1
  switch (p.state) {
    case 'ingested': return 3
    case 'needs_revision': return 6
    case 'mapping_approved': return 4
    case 'reported': return 4
    case 'families_approved': return 5
    case 'awaiting_review': return 6
    default: {
      if (!p.items_id) return 5
      // only the newest item set counts: after a rebuild its questions go to Gate 3 again
      const decided = Object.values(p.reviews ?? {}).find((r) => r.status === 'decided' && r.current)
      if (decided?.outcome === 'packageable') return job?.kind === 'build' && job.status === 'running' ? 5 : 7
      if (decided) return 6
      return Object.values(p.packages ?? {}).some((k) => k.current) && !p.open_review ? 7 : 6
    }
  }
}

export function Workflow() {
  const { id } = useParams()
  const nav = useNavigate()
  const notice = (useLocation().state as { notice?: string } | null)?.notice ?? null
  const reduce = useReducedMotion()
  const [h, setH] = useState<Health | null>(null)
  const [project, setProject] = useState<Project | null>(null)
  const [job, setJob] = useState<JobView>(null)
  const [viewing, setViewing] = useState<number | null>(null)
  const [problems, setProblems] = useState<string[]>([])
  const [busy, setBusy] = useState(false)
  const [loading, setLoading] = useState(Boolean(id))
  const [ask, setAsk] = useState<'restart' | 'delete' | null>(null)
  const [by, setByState] = useState(() => { try { return localStorage.getItem('tf-name') ?? '' } catch { return '' } })
  const setBy = (v: string) => { setByState(v); try { localStorage.setItem('tf-name', v) } catch { /* a convenience only */ } }
  const events = useRef<JobEvent[]>([])
  const jobStart = useRef(0)
  const headings = useRef<(HTMLHeadingElement | null)[]>([])

  useEffect(() => { health().then(setH, (e) => setProblems(problemsOf(e))) }, [])

  const pullJob = useCallback(async (pid: string) => {
    let v = await api<JobView>(`/projects/${pid}/job?since=${events.current.length}`)
    if (v && v.started !== jobStart.current) {
      const fresh = jobStart.current !== 0 || events.current.length > 0
      jobStart.current = v.started
      events.current = []
      if (fresh) v = await api<JobView>(`/projects/${pid}/job?since=0`)
    }
    if (v) {
      events.current = [...events.current, ...v.events.filter((e) => e.n > events.current.length)]
      setJob({ ...v, events: events.current })
    } else setJob(null)
    return v
  }, [])

  const refresh = useCallback(async () => {
    if (!id) return
    setProject(await api<Project>(`/projects/${id}`))
  }, [id])

  const haveHealth = h !== null
  useEffect(() => {
    if (!haveHealth) return
    setJob(null); events.current = []; jobStart.current = 0; setViewing(null)
    if (!id) { setProject(null); setLoading(false); return }
    let live = true
    setLoading(true)
    Promise.all([api<Project>(`/projects/${id}`), pullJob(id)]).then(
      ([p]) => { if (live) { setProject(p); setLoading(false) } },
      (e) => { if (live) { setProblems(problemsOf(e)); setLoading(false); setProject(null); nav('/start', { replace: true }) } },
    )
    return () => { live = false }
  }, [id, haveHealth, pullJob, nav])

  const shown = useRef(id)
  useEffect(() => { shown.current = id }, [id])
  const running = job?.status === 'running'
  useEffect(() => {
    if (!id || !running) return
    let stop = false
    let timer = 0
    const tick = async () => {
      try {
        const v = await pullJob(id)
        if (v && v.status !== 'running') {
          // the job ending stops this loop, so this last refresh must not depend on it
          const p = await api<Project>(`/projects/${id}`)
          if (shown.current === id) { setProject(p); if (v.kind === 'read' && v.status === 'done') setViewing(2); health(true).then(setH, () => undefined) }
          return
        }
      } catch { /* a dropped poll is tried again */ }
      if (!stop) timer = window.setTimeout(tick, 700)
    }
    timer = window.setTimeout(tick, 350)
    return () => { stop = true; window.clearTimeout(timer) }
  }, [id, running, pullJob])

  // a reviewer may decide elsewhere while this page waits
  const waiting = project?.state === 'awaiting_review' && project.open_review && project.reviews?.[project.open_review]?.route === 'designated-reviewer'
  useEffect(() => {
    if (!waiting) return
    const t = setInterval(() => { refresh().catch(() => undefined) }, 10000)
    return () => clearInterval(t)
  }, [waiting, refresh])

  const run = useCallback(async <T,>(work: () => Promise<T>): Promise<T | undefined> => {
    setBusy(true); setProblems([])
    try {
      const before = jobStart.current
      const r = await work()
      const v = id ? await pullJob(id).catch(() => undefined) : undefined
      // a job this action started may already have finished (a quick evidence check does):
      // then the project the action returned is out of date, so read it again
      if (id && v && v.started !== before && v.status !== 'running' && r && typeof r === 'object' && 'state' in r) {
        const fresh = await api<Project>(`/projects/${id}`).catch(() => undefined)
        if (fresh) return { ...r, ...fresh } as T
      }
      return r
    } catch (e) {
      setProblems(problemsOf(e))
    } finally { setBusy(false) }
  }, [id, pullJob])

  const current = loading ? 0 : stepOf(project, job)
  const at = viewing !== null && viewing < current ? viewing : current
  // once the reading is done, going back to it (or before it) means reading again, so ask first
  const rereads = (i: number) => i <= READING && current > READING && Boolean(project?.reading)
  const go = (i: number) => {
    setProblems([])
    if (rereads(i)) { if (!running) setAsk('restart'); return }
    setViewing(i >= current ? null : i)
  }

  const before = useRef(at)
  useEffect(() => {
    if (before.current !== at) {
      before.current = at
      window.scrollTo({ top: 0, behavior: reduce ? 'auto' : 'smooth' })
      headings.current[at]?.focus({ preventScroll: true })
    }
    document.title = `${STEPS[at].title} | TraceForge`
  }, [at, reduce])

  if (!h || loading)
    return (
      <div className="flow"><TopBar />
        <main className="flow-wait">{problems.length ? <Problems lines={problems} onClose={() => setProblems([])} /> : <Thinking about="overview" />}</main>
      </div>
    )

  const ahead = current === 1 ? 'Next: choose a model' : `Next: ${STEPS[current].title.toLowerCase()}`
  const ctx: Ctx = { project, health: h, job, by, setBy, past: at < current, refresh, accept: (p) => { setProject(p); setViewing(null) }, run, busy, go, ahead }
  return (
    <div className="flow">
      <TopBar>
        <AdminControl health={h} onChange={() => { health(true).then(setH, () => undefined) }} />
        {project && <span className="flow-name">{project.name}</span>}
        {project && (
          <>
            {project.reading && <button type="button" className="icon-btn" aria-label="Read it again from the start" title="Read it again" disabled={running} onClick={() => setAsk('restart')}><Refresh /></button>}
            <button type="button" className="icon-btn" aria-label="Delete this dataset" title="Delete" onClick={() => setAsk('delete')}><Trash /></button>
          </>
        )}
      </TopBar>
      <nav className="rail" aria-label="Steps">
        <ol>
          {STEPS.map((s, i) => (
            <li key={s.key} className={i < current ? 'is-done' : i === current ? 'is-now' : ''}>
              <button type="button" disabled={i > current || (running && rereads(i))} aria-current={i === at ? 'step' : undefined} aria-label={s.short} onClick={() => go(i)}>
                <i aria-hidden="true">{i < current ? <Check /> : null}</i><span>{s.short}</span>
              </button>
            </li>
          ))}
        </ol>
      </nav>
      <main className="deck">
        {STEPS.map((s, i) => {
          const off = i - at
          if (Math.abs(off) > 2) return null
          const mid = off === 0
          const Body = s.body
          return (
            <motion.section
              key={s.key}
              className={`card-slot ${mid ? 'is-mid' : 'is-side'}`}
              aria-hidden={!mid}
              inert={!mid}
              initial={false}
              animate={{
                transform: reduce ? (mid ? 'translateX(0%)' : `translateX(${Math.sign(off) * 106}%)`) : `translateX(${off * 106}%) scale(${mid ? 1 : 0.94})`,
                opacity: mid ? 1 : Math.abs(off) === 1 ? 0.45 : 0,
              }}
              transition={{ duration: reduce ? 0 : 0.5, ease: [0.77, 0, 0.175, 1], opacity: { duration: 0.35, ease: [0.23, 1, 0.32, 1] } }}
              aria-labelledby={`h-${s.key}`}
            >
              <div className="sheet-card">
                <header className="step-head">
                  <s.icon aria-hidden="true" />
                  <div>
                    <h1 id={`h-${s.key}`} tabIndex={-1} ref={(el) => { headings.current[i] = el }}>{s.title}</h1>
                    <p className="step-lede">{s.line}</p>
                  </div>
                </header>
                {mid ? (
                  <motion.div className="step-body" initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ duration: 0.25, delay: reduce ? 0 : 0.18 }}>
                    {!id && notice && <Notice text={notice} onDone={() => nav('/start', { replace: true, state: null })} />}
                    <Problems lines={problems} onClose={() => setProblems([])} />
                    <Body {...ctx} />
                  </motion.div>
                ) : <Ghost />}
              </div>
            </motion.section>
          )
        })}
      </main>
      <Dialog open={ask === 'restart'} title="Read it again?" onClose={() => setAsk(null)} actions={<>
        <Button kind="quiet" onClick={() => setAsk(null)}>Keep this reading</Button>
        <Button busy={busy} onClick={async () => { const p = await run(() => api<Project>(`/projects/${id}/restart`, {})); if (p) { setJob(null); events.current = []; setProject(p); setViewing(null) } setAsk(null) }}>Read again</Button>
      </>}><p>The decisions made on this reading will not carry over. You can choose another model.</p></Dialog>
      <Dialog open={ask === 'delete'} title="Delete this dataset?" onClose={() => setAsk(null)} actions={<>
        <Button kind="quiet" onClick={() => setAsk(null)}>Keep it</Button>
        <Button busy={busy} onClick={async () => {
          const done = await run(() => api<{ ok: boolean }>(`/projects/${id}`, undefined, { method: 'DELETE' }))
          setAsk(null)
          if (done?.ok) nav('/start', { state: { notice: 'Dataset deleted.' } })
        }}>Delete</Button>
      </>}><p>This removes the files, the run and any package from the server now. It cannot be undone.</p></Dialog>
    </div>
  )
}

function TopBar({ children }: { children?: ReactNode }) {
  return <header className="flow-bar"><Link to="/" aria-label="TraceForge, home"><Wordmark /></Link><div>{children}</div></header>
}

/** What a neighbouring step shows while it waits its turn. */
const Ghost = () => <div className="ghost" aria-hidden="true"><i /><i /><i /><i /></div>
