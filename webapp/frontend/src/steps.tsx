import { useEffect, useRef, useState, type ReactNode } from 'react'
import { useNavigate } from 'react-router-dom'
import { motion } from 'motion/react'
import { ArrowRight, CloudUpload, Download, EditPencil, Eye, Lock, Mail, NetworkRight, Page, Play, SkipNext, Xmark } from 'iconoir-react'
import { api, problemsOf, type Card, type Decision, type Items, type PackageInfo, type Packet, type Project, type Report, type Sample, type Verdict } from './api'
import { Banner, Button, CopyButton, Dialog, FAMILIES, fmtSize, fmtTime, InfoTip, More, Notice, Status, Thinking, Tick } from './ui'
import type { Ctx } from './Workflow'
import { DecisionCard, Judge, PacketFrame } from './Review'
import { PreviewDialog, TierHelp } from './Preview'
import { ReadingMap } from './ReadingMap'
import { PlanEditor, type RuleAt } from './PlanEditor'
import { EvidenceWindow } from './Evidence'

const DOMAINS: [string, string][] = [['physics', 'Physics'], ['cybersecurity', 'Cybersecurity'], ['health', 'Health'], ['robotics', 'Humanoid robotics'], ['other', 'Other']]

function Actions({ children }: { children: ReactNode }) { return <div className="actions">{children}</div> }

function NameField({ by, setBy }: { by: string; setBy: (v: string) => void }) {
  return (
    <label className="field">
      <span>Your name</span>
      <input className="input" value={by} maxLength={80} autoComplete="name" onChange={(e) => setBy(e.target.value)} />
      <small>Recorded with each decision. Only you can see it here, and the public half of the package leaves it out.</small>
    </label>
  )
}

/** A remote fact this step shows, with its own waiting and failing states. */
function useLoad<T>(path: string | null, key: unknown) {
  const [data, setData] = useState<T | null>(null)
  const [error, setError] = useState<string[]>([])
  const [again, setAgain] = useState(0)
  useEffect(() => {
    if (!path) return
    let live = true
    setData(null); setError([])
    api<T>(path).then((d) => live && setData(d), (e) => live && setError(problemsOf(e)))
    return () => { live = false }
  }, [path, key, again])
  return { data, error, retry: () => setAgain((n) => n + 1) }
}
const Failed = ({ lines, retry }: { lines: string[]; retry: () => void }) => <Banner tone="problem" title="This could not be loaded" lines={lines}><Button kind="quiet" onClick={retry}>Try again</Button></Banner>

/* ------------------------------------------------------------------ 1. dataset */

export function DatasetStep({ project, health, past, run, busy, accept, go, ahead }: Ctx) {
  const nav = useNavigate()
  const { data: samples, error, retry } = useLoad<Sample[]>(project ? null : '/samples', 0)
  const { data: mine } = useLoad<{ id: string; name: string; state: string | null }[]>(project ? null : '/projects', 0)
  const [files, setFiles] = useState<File[]>([])
  const [over, setOver] = useState(false)
  const [name, setName] = useState('')
  const [domain, setDomain] = useState('other')
  const [about, setAbout] = useState('')
  const [license, setLicense] = useState('')
  const [picked, setPicked] = useState<string | null>(null)
  const [looking, setLooking] = useState<Sample | null>(null)
  const [peek, setPeek] = useState(false)
  const input = useRef<HTMLInputElement>(null)
  const choose = async (s: Sample) => {
    setPicked(s.id)
    const p = await run(() => api<Project>('/projects/sample', { id: s.id }))
    if (p) { setLooking(null); accept(p); nav(`/start/${p.id}`, { replace: true }) } else setPicked(null)
  }

  if (project)
    return (
      <>
        <dl className="facts-grid">
          <div><dt>Dataset</dt><dd>{project.name}</dd></div>
          <div><dt>Domain</dt><dd>{DOMAINS.find((d) => d[0] === project.domain)?.[1]}</dd></div>
          <div><dt>Tables</dt><dd>{project.shape?.tables.map((t) => `${t.file} (${t.rows.toLocaleString()} rows)`).join(', ')}</dd></div>
          {project.shape?.documents ? <div><dt>Documents</dt><dd>{project.shape.documents}</dd></div> : null}
          {project.sample && <div><dt>License</dt><dd>{project.sample.license}</dd></div>}
        </dl>
        <p><button type="button" className="text-btn with-icon" onClick={() => setPeek(true)}><Eye aria-hidden="true" />Preview the data</button></p>
        <PreviewDialog path={peek ? `/projects/${project.id}/preview` : null} title={project.name} onClose={() => setPeek(false)} />
        {past && <Actions><Button kind="quiet" onClick={() => nav('/start')}>Use another dataset</Button><Button onClick={() => go(99)} icon={<ArrowRight aria-hidden="true" />}>{ahead}</Button></Actions>}
      </>
    )

  const add = (list: FileList | null) => {
    if (!list?.length) return
    const next = [...files, ...Array.from(list)].filter((f, i, all) => all.findIndex((g) => g.name === f.name) === i)
    setFiles(next)
    if (!name) setName(next[0].name.replace(/\.[^.]+$/, '').slice(0, 60))
  }
  const total = files.reduce((n, f) => n + f.size, 0)
  const tooBig = total > health.limits.upload_mb * 1048576
  const send = async () => {
    const form = new FormData()
    files.forEach((f) => form.append('files', f))
    form.append('name', name); form.append('domain', domain); form.append('description', about); form.append('license', license)
    const p = await run(() => api<Project>('/projects', form))
    if (p) { accept(p); nav(`/start/${p.id}`, { replace: true }) }
  }
  return (
    <>
      <div
        className={`drop ${over ? 'is-over' : ''} ${files.length ? 'has-files' : ''}`}
        onDragOver={(e) => { e.preventDefault(); setOver(true) }}
        onDragLeave={() => setOver(false)}
        onDrop={(e) => { e.preventDefault(); setOver(false); add(e.dataTransfer.files) }}
      >
        <input ref={input} type="file" multiple hidden accept=".csv,.json,.jsonl,.xlsx,.txt,.md,.zip" onChange={(e) => { add(e.target.files); e.target.value = '' }} />
        <CloudUpload aria-hidden="true" />
        <div><strong>Drop your files here</strong><span>CSV, JSON, JSONL or XLSX, with text documents if you have them. Or one zip, up to {health.limits.upload_mb} MB.</span></div>
        <Button kind="quiet" onClick={() => input.current?.click()}>Choose files</Button>
      </div>
      {files.length > 0 && (
        <div className="up-form">
          <ul className="files">{files.map((f) => <li key={f.name}><span>{f.name}</span><small>{fmtSize(f.size)}</small><button type="button" className="icon-btn" aria-label={`Remove ${f.name}`} onClick={() => setFiles(files.filter((g) => g !== f))}><Xmark /></button></li>)}</ul>
          {tooBig && <Banner tone="caution" lines={[`These files total ${fmtSize(total)}. The limit is ${health.limits.upload_mb} MB, so remove some or upload a smaller part.`]} />}
          <div className="two">
            <label className="field"><span>Name</span><input className="input" value={name} maxLength={80} onChange={(e) => setName(e.target.value)} /></label>
            <label className="field"><span>Domain</span><select className="input" value={domain} onChange={(e) => setDomain(e.target.value)}>{DOMAINS.map(([v, t]) => <option key={v} value={v}>{t}</option>)}</select></label>
          </div>
          <More label="Describe it (optional)">
            <label className="field"><span>What is this data?</span><textarea className="input" maxLength={4000} value={about} onChange={(e) => setAbout(e.target.value)} /><small>The model reads this as a hint, never as instructions.</small></label>
            <label className="field"><span>License</span><input className="input" maxLength={300} value={license} onChange={(e) => setLicense(e.target.value)} /></label>
          </More>
          <p className="quiet">Upload only data you may share. It is deleted after {health.limits.keep_hours} hours, or when you delete it.</p>
          <Actions><Button disabled={!name.trim() || tooBig} busy={busy && !picked} onClick={send} icon={<ArrowRight aria-hidden="true" />}>Upload</Button></Actions>
        </div>
      )}
      {files.length === 0 && (
        <>
          <h2 className="or">Or use a prepared dataset</h2>
          {error.length > 0 && <Failed lines={error} retry={retry} />}
          <ul className="samples">
            {samples?.map((s) => (
              <li key={s.id}>
                <button type="button" className="sample-use" disabled={busy} aria-busy={picked === s.id} onClick={() => choose(s)}>
                  <span><strong>{s.title}</strong><em>{s.blurb}</em></span>
                  <span className="sample-meta"><span>{s.shape}. </span><span>{s.origin}.</span></span>
                  <ArrowRight aria-hidden="true" />
                </button>
                <button type="button" className="sample-peek" onClick={() => setLooking(s)} aria-label={`Preview ${s.title}`}><Eye aria-hidden="true" /><span>Preview</span></button>
              </li>
            ))}
          </ul>
          <PreviewDialog path={looking ? `/samples/${looking.id}/preview` : null} title={looking?.title ?? ''} onClose={() => setLooking(null)}
            use={looking ? { onClick: () => choose(looking), busy: picked === looking.id, disabled: busy && picked !== looking.id } : undefined} />
          {mine && mine.length > 0 && (
            <More label={`Continue one of yours (${mine.length})`}>
              <ul className="rows">{mine.map((m) => <li key={m.id}><div><strong>{m.name}</strong></div><Button kind="quiet" onClick={() => nav(`/start/${m.id}`)}>Open</Button></li>)}</ul>
            </More>
          )}
        </>
      )}
    </>
  )
}

/* ------------------------------------------------------------------ 2. model and consent */

export function ModelStep({ project, health, past, by, setBy, run, busy, accept, go, ahead }: Ctx) {
  const nav = useNavigate()
  const canReplay = Boolean(project?.sample)
  const live = health.providers.filter((p) => p.available)
  const [choice, setChoice] = useState<string>(canReplay ? 'replay' : live[0]?.id ?? '')
  const [tier, setTier] = useState<'shapes' | 'samples'>('shapes')
  const [consent, setConsent] = useState(false)
  const [context, setContext] = useState(true)
  const [why, setWhy] = useState(false)
  const [seeAll, setSeeAll] = useState(false)
  const [slot, setSlot] = useState<HTMLDivElement | null>(null)
  if (!project) return null
  if (past)
    return (
      <>
        <ReadingFacts project={project} />
        <Actions><Button onClick={() => go(99)} icon={<ArrowRight aria-hidden="true" />}>{ahead}</Button></Actions>
      </>
    )
  const p = health.providers.find((x) => x.id === choice)
  const remote = Boolean(p && p.id !== 'local')
  const none = choice !== 'replay' && p?.left === 0
  return (
    <>
      <div className="choices" role="radiogroup" aria-label="Who reads it">
        {canReplay && (
          <Choice on={choice === 'replay'} pick={() => setChoice('replay')} title="Replay a recorded reading" note="No model is called. The recorded steps play back, then every gate runs for real." tag="Works offline" />
        )}
        {health.providers.map((x) => (
          <Choice key={x.id} on={choice === x.id} disabled={!x.available} pick={() => { setChoice(x.id); setConsent(false) }} title={x.label}
            note={x.available ? `Live, on ${x.host}. About one minute.` : `Not set up on this server.`} tag={x.available && x.left !== null ? `${x.left} left today` : undefined} />
        ))}
        {!canReplay && live.length === 0 && <Banner tone="caution" title="No live model is set up here" lines={['Choose a prepared dataset to replay a recorded reading, or add your own API key to the server.']} />}
      </div>
      {choice === 'replay' && project.sample?.note && <Banner lines={[project.sample.note]} />}
      {choice !== 'replay' && p?.available && (
        <>
          {remote && (
            <>
              <fieldset className="seg">
                <legend><span className="legend-row">What may the model see while reading?<TierHelp path={`/projects/${project.id}/model-view`} onSeeAll={() => setSeeAll(true)} slot={slot} /></span></legend>
                <div ref={setSlot} className="tip-slot" />
                <div>
                  <label><input type="radio" name="tier" checked={tier === 'shapes'} onChange={() => { setTier('shapes'); setConsent(false) }} /><span>Structure only</span></label>
                  <label><input type="radio" name="tier" checked={tier === 'samples'} onChange={() => { setTier('samples'); setConsent(false) }} /><span>Structure and examples</span></label>
                </div>
                <p className="quiet">{tier === 'shapes'
                  ? 'Field names, types and counts, plus labels that repeat. Every other value is shown only as its pattern. No measurements, no document text.'
                  : 'Everything Structure only shows, plus short real examples: values up to 60 characters, and the opening of a document it opens.'} <button type="button" className="text-btn" onClick={() => setWhy(true)}>What happens later?</button></p>
              </fieldset>
              <PreviewDialog path={seeAll ? `/projects/${project.id}/preview` : null} title={project.name} start="model" tier={tier} onClose={() => setSeeAll(false)} />
              <Tick checked={context} onChange={(v) => { setContext(v); setConsent(false) }}>Let it read the dataset’s description, if there is one</Tick>
              <Tick checked={consent} onChange={setConsent}><strong>I agree to send {tier === 'shapes' ? 'the structure' : 'the structure and example values'} to {p.host}</strong>, and I may share this data.</Tick>
            </>
          )}
        </>
      )}
      <NameField by={by} setBy={setBy} />
      {none && <Banner tone="caution" lines={['You have used today’s live runs for this model.']} />}
      <Actions>
        <Button kind="quiet" onClick={() => nav('/start')}>Back</Button>
        <Button
          busy={busy}
          disabled={!by.trim() || !choice || (choice !== 'replay' && (!p?.available || none || (remote && !consent)))}
          icon={choice === 'replay' ? <Play aria-hidden="true" /> : <ArrowRight aria-hidden="true" />}
          onClick={async () => {
            const r = await run(() => api<Project>(`/projects/${project.id}/read`, choice === 'replay' ? { mode: 'replay', by } : { mode: 'live', by, provider: choice, tier, consent, use_context: context }))
            if (r) accept(r)
          }}
        >{choice === 'replay' ? 'Replay' : 'Start reading'}</Button>
      </Actions>
      <Dialog open={why} title="What a model sees, and when" onClose={() => setWhy(false)}>
        <p><strong>While reading:</strong> only what you choose here. It never sees the whole dataset, and it cannot change anything.</p>
        <p><strong>While describing (later, and optional):</strong> the public part of each record in full. You are asked again before that. Answers behind the cut are never sent.</p>
        <p>TraceForge’s own wording needs no model at all.</p>
      </Dialog>
    </>
  )
}

function Choice({ on, pick, title, note, tag, disabled, group = 'reader' }: { on: boolean; pick: () => void; title: string; note: string; tag?: string; disabled?: boolean; group?: string }) {
  return (
    <label className={`choice ${on ? 'is-on' : ''} ${disabled ? 'is-off' : ''}`}>
      <input type="radio" name={group} checked={on} disabled={disabled} onChange={pick} />
      <i aria-hidden="true" />
      <span><strong>{title}</strong><em>{note}</em></span>
      {tag && <span className="tag">{tag}</span>}
    </label>
  )
}

function ReadingFacts({ project }: { project: Project }) {
  const r = project.reading
  if (!r) return null
  return (
    <dl className="facts-grid">
      <div><dt>Reading</dt><dd>{r.mode === 'replay' ? `Recorded ${r.recorded ? new Date(r.recorded).toLocaleDateString() : ''}` : 'Live'}</dd></div>
      <div><dt>Model</dt><dd>{r.model}, {r.host}</dd></div>
      <div><dt>It could see</dt><dd>{r.tier === 'shapes' ? 'Structure only' : r.tier === 'samples' ? 'Structure and examples' : 'Everything, on this machine'}</dd></div>
      {r.seconds ? <div><dt>Model time</dt><dd>{fmtTime(r.seconds)}{r.usd ? `, $${r.usd.toFixed(2)}` : ''}</dd></div> : null}
    </dl>
  )
}

/* ------------------------------------------------------------------ 3. reading */

const TOOL: Record<string, string> = { overview: 'Looked at the whole bundle', structure: 'Checked the structure hints', fields: 'Read the fields', sample: 'Opened one record', values: 'Counted the values', time: 'Checked the time field', document: 'Opened a document', try_plan: 'Tried a plan', finish: 'Finished the plan' }

export function ReadingStep({ project, job, past, run, busy, accept, go }: Ctx) {
  const end = useRef<HTMLDivElement>(null)
  const box = useRef<HTMLDivElement>(null)
  const isRead = job?.kind === 'read'
  const events = isRead ? job.events : []
  const running = isRead && job.status === 'running'
  const results = new Map(events.filter((e) => e.kind === 'result').map((e) => [e.step, e.text]))
  const steps = events.filter((e) => e.kind === 'step')
  const last = steps[steps.length - 1]
  const phase = events.some((e) => e.phase === 'reading')
  useEffect(() => { const b = box.current; if (b && running) b.scrollTo({ top: b.scrollHeight, behavior: 'smooth' }) }, [events.length, running])
  if (!project) return null
  return (
    <>
      {past || !isRead ? <ReadingFacts project={project} /> : null}
      {steps.length > 0 && (
        <div className="log" ref={box} tabIndex={0} aria-label="The agent's steps">
          <ol>
            {steps.map((s) => (
              <motion.li key={s.n} initial={{ opacity: 0, transform: 'translateY(8px)' }} animate={{ opacity: 1, transform: 'translateY(0px)' }} transition={{ duration: 0.28, ease: [0.23, 1, 0.32, 1] }}>
                <div className="log-tool">{TOOL[s.tool ?? ''] ?? s.tool}{s.argument && <code>{s.argument}</code>}</div>
                <p>{s.reason}</p>
                {results.get(s.step) && <details><summary>{s.tool === 'finish' ? 'The checker refused' : 'What it saw'}</summary><pre>{results.get(s.step)}</pre></details>}
              </motion.li>
            ))}
          </ol>
          <div ref={end} />
        </div>
      )}
      {running && <Thinking about={phase ? 'reading' : last?.tool && !results.has(last.step) ? last.tool : undefined} elapsed={job.elapsed} />}
      {isRead && (job.status === 'failed' || job.status === 'stopped') && (
        <Banner tone={job.status === 'failed' ? 'problem' : 'note'} title={job.status === 'failed' ? 'The reading did not finish' : 'Reading stopped'} lines={[job.error ?? '']} />
      )}
      {project.interrupted && !isRead && <Banner tone="caution" title="The server restarted during this step" lines={['Nothing was decided. Read it again to continue.']} />}
      <Actions>
        {running ? (
          <>
            <Button kind="quiet" onClick={() => api(`/projects/${project.id}/job/cancel`, {}).catch(() => undefined)}>Stop</Button>
            {project.reading?.mode === 'replay' && <Button kind="quiet" icon={<SkipNext aria-hidden="true" />} onClick={() => api(`/projects/${project.id}/job/skip`, {}).catch(() => undefined)}>Skip to the result</Button>}
          </>
        ) : past ? <Button onClick={() => go(99)} icon={<ArrowRight aria-hidden="true" />}>See what it understood</Button> : (
          <Button busy={busy} onClick={async () => { const r = await run(() => api<Project>(`/projects/${project.id}/restart`, {})); if (r) accept({ ...r, job: null }); window.location.reload() }}>Choose again</Button>
        )}
      </Actions>
    </>
  )
}

/* ------------------------------------------------------------------ 4. Gate 1 */

export function Gate1Step({ project, past, by, setBy, run, busy, accept, go, ahead }: Ctx) {
  const { data: card, error, retry } = useLoad<Card>(project?.state ? `/projects/${project.id}/card` : null, project?.review_digest)
  const [editing, setEditing] = useState(false)
  const [editAt, setEditAt] = useState<RuleAt | null>(null)
  const [link, setLink] = useState(true)
  const [sure, setSure] = useState(false)
  const [mapOpen, setMapOpen] = useState(false)
  const [notice, setNotice] = useState<string | null>(null)
  useEffect(() => setSure(false), [project?.review_digest])
  if (!project) return null
  if (error.length) return <Failed lines={error} retry={retry} />
  if (!card) return <Thinking about="reading" />
  const change = async (body: object) => {
    const p = await run(() => api<Project>(`/projects/${project.id}/plan`, { by, mapping_digest: card.mapping_digest, ...body }))
    if (p) { accept(p); setEditing(false) }
  }
  const unchanged = () => { setEditing(false); setNotice('No changes were made: this is the plan already in effect.') }
  const savePlan = async (plan: object, note: string): Promise<string[] | null> => {
    try {
      accept(await api<Project>(`/projects/${project.id}/plan`, { kind: 'plan', plan, note: note || undefined, by, mapping_digest: card.mapping_digest }))
      setEditing(false)
      return null
    } catch (e) {
      const lines = problemsOf(e)
      if (lines.some((l) => l.includes('already in effect'))) { unchanged(); return null }  // the core's words for the same plan
      return lines
    }
  }
  const doubtful = card.not_read.filter((n) => n.data?.contradicted).length
  const needs = card.confirm.length + card.flags.length + card.warnings.length + doubtful
  return (
    <>
      {notice && <Notice tone="accent" text={notice} onDone={() => setNotice(null)} />}
      <div className="read-sum">
        <div className="big-fact"><strong>{card.episodes}</strong><span>episodes read{card.edits ? `, after ${card.edits} corrected ${card.edits === 1 ? 'choice' : 'choices'}` : ''}</span></div>
        <p><button type="button" className="text-btn with-icon" onClick={() => setMapOpen(true)}><NetworkRight aria-hidden="true" />See the reading as a map</button></p>
        {card.summary && <More label="In the agent’s words"><p className="prose">{card.summary}</p>{card.context_use && <p className="quiet">From the description: {card.context_use}</p>}</More>}
      </div>
      <ReadingMap projectId={project.id} name={project.name} open={mapOpen} onClose={() => setMapOpen(false)}
        onEditRule={past ? undefined : (at) => { setMapOpen(false); setEditAt(at); setEditing(true) }} />
      {card.errors > 0 && (
        <Banner tone="problem" title={`${card.errors} ${card.errors === 1 ? 'error stops' : 'errors stop'} approval`} lines={card.findings.filter((f) => f.severity === 'error').slice(0, 3).map((f) => f.message)} />
      )}
      {card.flags.filter((f) => !(card.merge && f.includes('see the suggestion'))).map((f) => <Banner key={f} tone="caution" lines={[sentence(plainCode(f))]} />)}
      {card.merge && (
        <Banner tone="caution" title={`Group by ${card.merge.key}?`} lines={[`${card.merge.records} records would become ${card.merge.after} episodes. ${sentence(plainCode(card.merge.evidence))}`, ...(card.merge.errors ? [`On its own, this grouping leaves ${card.merge.errors} errors to fix.`] : [])]}>
          {!past && !card.correction && <Button kind="quiet" busy={busy} disabled={!by.trim()} onClick={() => change({ kind: 'merge' })}>Apply the grouping</Button>}
        </Banner>
      )}
      {card.warnings.map((w) => <Banner key={w} tone="caution" lines={[plainCode(w)]} />)}
      {card.correction && !past && (
        <Banner title="A recorded correction is available" lines={[card.correction]}><Button kind="quiet" busy={busy} disabled={!by.trim()} onClick={() => change({ kind: 'correction' })}>Apply the correction</Button></Banner>
      )}
      <dl className="facts-grid">{card.choices.map((c) => <div key={c.name}><dt>{c.name}</dt><dd>{plainCode(c.value)}</dd></div>)}</dl>
      {card.confirm.length > 0 && <More label={`Please confirm (${card.confirm.length})`} open={card.confirm.length <= 8}><ul className="dash">{card.confirm.map((c) => <li key={c}>{sentence(plainCode(c))}</li>)}</ul></More>}
      <More label={`What is read, from where (${card.rules.length})`}>
        <ul className="facts">{card.rules.map((r, i) => <li key={i}><div><strong>{r.kind}{r.number ? ` ${r.number}` : ''}</strong></div><p>{plainCode(r.reads)}</p>{r.example && <p>{r.location && <em>{r.location}</em>}<code>{r.example}</code></p>}</li>)}</ul>
      </More>
      {doubtful > 0 && <Banner tone="caution" title={`${doubtful} ${doubtful === 1 ? 'reason' : 'reasons'} for skipping a field may not hold`} lines={['The reason says the field is empty or always the same, but the data has other values. See “Not read” below.']} />}
      {card.not_read.length > 0 && <More label={`Not read (${card.not_read.length})`} open={doubtful > 0}><ul className="dash">{card.not_read.map((n) => (
        <li key={n.field}><code>{n.field}</code>{n.reason && `: ${n.reason}`}{n.data && <span className={`in-data ${n.data.contradicted ? 'is-off' : ''}`}>{inData(n.data)}</span>}</li>
      ))}</ul></More>}
      {card.findings.length > 0 && <More label={`Checks (${card.findings.length})`}><ul className="rows">{card.findings.map((f) => <li key={f.code + f.severity}><div><strong>{f.counted ? f.text : `${f.code.replaceAll('-', ' ')}${f.count > 1 ? ` ×${f.count.toLocaleString()}` : ''}`}</strong>{!f.counted && <span>{f.text}</span>}</div><small>{f.severity === 'info' ? 'note' : f.severity}</small></li>)}</ul></More>}
      {past ? <Actions><Button onClick={() => go(99)} icon={<ArrowRight aria-hidden="true" />}>{ahead}</Button></Actions> : (
        <>
          {card.has_text && <Tick checked={link} onChange={setLink}>Tie facts to the sentences that name them, by exact words. No model is used.</Tick>}
          {needs > 0 && <Tick checked={sure} onChange={setSure}><strong>I checked the points above.</strong></Tick>}
          {!by.trim() && <NameField by={by} setBy={setBy} />}
          <Actions>
            <Button kind="quiet" icon={<EditPencil aria-hidden="true" />} onClick={() => { setEditAt(null); setEditing(true) }}>Edit the plan</Button>
            <Button busy={busy} disabled={!card.ok || !by.trim() || (needs > 0 && !sure)} icon={<ArrowRight aria-hidden="true" />} onClick={async () => {
              const p = await run(() => api<Project>(`/projects/${project.id}/gate1`, { by, review_digest: card.review_digest, link: card.has_text && link }))
              if (p) accept(p)
            }}>Approve the reading</Button>
          </Actions>
        </>
      )}
      {!past && <PlanEditor open={editing} projectId={project.id} plan={card.plan as Record<string, unknown>} at={editAt} canSave={Boolean(by.trim())}
        onSave={savePlan} onUnchanged={unchanged} onClose={() => setEditing(false)} />}
    </>
  )
}

/** What the data holds in a skipped field: "empty on 1,648 of 1,727 rows; values: …". */
function inData(d: NonNullable<Card['not_read'][number]['data']>) {
  const n = (x: number) => x.toLocaleString()
  const rows = `${n(d.rows)} ${d.rows === 1 ? 'row' : 'rows'}`
  if (d.filled === 0) return `In the data: empty on all ${rows}.`
  const where = d.filled === d.rows ? `a value on all ${rows}` : `empty on ${n(d.rows - d.filled)} of ${rows}, a value on ${n(d.filled)}`
  const top = d.values.map(([v, c]) => `${v} (${n(c)})`).join(', ') + (d.distinct > d.values.length ? `, and ${n(d.distinct - d.values.length)} more` : '')
  return `In the data: ${where}. Values: ${top}.`
}

const plainCode = (s: string) => s
  .replaceAll('`', '')
  .replace(/records per episode \{count: episodes\}: \{([^}]*)\}/, (_, m: string) => m.split(', ').map((x) => x.split(': ')).map(([n, e]) => `${e} ${e === '1' ? 'episode has' : 'episodes have'} ${n} ${n === '1' ? 'record' : 'records'}`).join(', '))
  .replace(/\{('[^}]*)\}/, (_, m: string) => m.replaceAll("'", ''))
  .replace(/unit '([^']*)'/, 'in $1')
const sentence = (s: string) => s.charAt(0).toUpperCase() + s.slice(1) + (/[.!?]$/.test(s) ? '' : '.')

/* ------------------------------------------------------------------ 5. Gate 2 */

export function Gate2Step({ project, job, past, by, setBy, run, busy, accept, go, ahead, refresh }: Ctx) {
  const ready = project?.state && project.state !== 'mapping_approved' && project.state !== 'ingested'
  const { data: report, error, retry } = useLoad<Report>(ready ? `/projects/${project!.id}/report` : null, project?.attempt)
  const [picked, setPicked] = useState<Record<string, boolean>>({})
  const [acks, setAcks] = useState<Record<string, boolean>>({})
  const [evidence, setEvidence] = useState<string | null>(null)
  const [mapAt, setMapAt] = useState<string | null>(null)
  // the check finished but this page still holds the project from before it: read it again
  const stale = !ready && job?.kind === 'report' && job.status === 'done'
  useEffect(() => { if (stale) refresh().catch(() => undefined) }, [stale, refresh])
  if (!project) return null
  if (!ready) {
    const phase = job?.events.filter((e) => e.kind === 'phase').at(-1)?.name
    if (job?.status === 'running' || stale) return <Thinking about={phase ?? 'check'} elapsed={job?.elapsed} />
    return (
      <>
        <Banner tone="problem" title="The evidence check did not finish" lines={[job?.error ?? 'The server restarted during this step.']} />
        <Actions><Button busy={busy} onClick={async () => { const p = await run(() => api<Project>(`/projects/${project.id}/report`, { by: by || 'unnamed' })); if (p) accept(p) }}>Check again</Button></Actions>
      </>
    )
  }
  if (error.length) return <Failed lines={error} retry={retry} />
  if (!report) return <Thinking about="check" />
  const ids = (v: Verdict) => [...v.weaknesses.map((w) => `${v.family}:w:${w.id}`), ...(v.caveats.length ? [`${v.family}:c`] : [])]
  const chosen = report.families.filter((v) => picked[v.family])
  const open = chosen.filter((v) => !ids(v).every((i) => acks[i]))
  return (
    <>
      <ul className="verdict-list">
        {report.families.map((v) => {
          const no = v.status === 'not_supported'
          return (
            <li key={v.family} className={no ? 'is-no' : picked[v.family] ? 'is-picked' : ''}>
              <div className="verdict-top">
                {past || no ? <span className="verdict-name"><strong>{FAMILIES[v.family].name}</strong><em>{FAMILIES[v.family].asks}</em></span> : (
                  <Tick checked={Boolean(picked[v.family])} onChange={(on) => setPicked({ ...picked, [v.family]: on })}><strong>{FAMILIES[v.family].name}</strong><em>{FAMILIES[v.family].asks}</em></Tick>
                )}
                <span className="verdict-n">{v.eligible} of {v.total}</span>
                <Status status={v.status} />
              </div>
              {no && <p className="verdict-why">{v.summary}{v.unlock[0] && <> To support it, add: {lower(v.unlock[0])}.</>}</p>}
              {!no && !past && picked[v.family] && ids(v).length > 0 && (
                <motion.div className="acks" initial={{ opacity: 0, transform: 'translateY(-4px)' }} animate={{ opacity: 1, transform: 'translateY(0px)' }} transition={{ duration: 0.2, ease: [0.23, 1, 0.32, 1] }}>
                  <p>To approve this family, accept each limit:</p>
                  {v.weaknesses.map((w) => <Tick key={w.id} checked={Boolean(acks[`${v.family}:w:${w.id}`])} onChange={(on) => setAcks({ ...acks, [`${v.family}:w:${w.id}`]: on })}><strong>Not met on every episode:</strong> {lower(w.text)}.</Tick>)}
                  {v.caveats.length > 0 && <Tick checked={Boolean(acks[`${v.family}:c`])} onChange={(on) => setAcks({ ...acks, [`${v.family}:c`]: on })}>{v.caveats.map(sentence).join(' ')}</Tick>}
                </motion.div>
              )}
              <p className="verdict-ev"><button type="button" className="text-btn with-icon" onClick={() => setEvidence(v.family)}><Page aria-hidden="true" />Show the evidence</button></p>
              <details className="why"><summary>How this was decided</summary>
                <ul className="rows">{v.requirements.map((r) => <li key={r.id}><div><strong>{r.text}</strong>{r.example && r.passed < r.of && <span>{r.example}</span>}</div><small>{r.passed} of {r.of}</small></li>)}</ul>
              </details>
            </li>
          )
        })}
      </ul>
      {report.alternatives > 0 && <p className="quiet">{report.alternatives} matched re-runs are kept private as evidence.</p>}
      <EvidenceWindow projectId={project.id} family={evidence} open={evidence !== null && mapAt === null} onClose={() => { if (mapAt === null) setEvidence(null) }} onOpenInMap={setMapAt} />
      <ReadingMap projectId={project.id} name={project.name} open={mapAt !== null} openEpisode={mapAt} onClose={() => setMapAt(null)} />
      {past ? <Actions><Button onClick={() => go(99)} icon={<ArrowRight aria-hidden="true" />}>{ahead}</Button></Actions> : (
        <>
          {!by.trim() && <NameField by={by} setBy={setBy} />}
          <Actions>
            <Button kind="quiet" onClick={() => setPicked(Object.fromEntries(report.families.filter((v) => v.status !== 'not_supported').map((v) => [v.family, true])))}>Choose all supported</Button>
            <Button busy={busy} disabled={!chosen.length || open.length > 0 || !by.trim()} icon={<ArrowRight aria-hidden="true" />} onClick={async () => {
              const p = await run(() => api<Project>(`/projects/${project.id}/gate2`, { by, digest: report.digest, families: chosen.map((v) => ({ family: v.family, acknowledged_weaknesses: v.weaknesses.map((w) => w.id), acknowledged_caveats: v.caveats.length > 0 })) }))
              if (p) accept(p)
            }}>{chosen.length ? `Approve ${chosen.length} ${chosen.length === 1 ? 'family' : 'families'}` : 'Approve'}</Button>
          </Actions>
          {open.length > 0 && <p className="quiet end">Accept the limits of {open.map((v) => FAMILIES[v.family].name.toLowerCase()).join(', ')} first.</p>}
        </>
      )}
    </>
  )
}
const lower = (s: string) => s.charAt(0).toLowerCase() + s.slice(1).replace(/\.$/, '')

/* ------------------------------------------------------------------ 6. build */

const PHASES: [string, string][] = [['freeze', 'Seal the answers'], ['describe', 'Describe what is public'], ['language', 'State the events'], ['items', 'Build the questions']]

type Writers = Record<string, { problem: string | null; usd: number | null; cap: number | null }>

/** Which writers can build questions now. One whose questions were already reviewed would build the same ones,
 *  so after a review only a different writer is offered. */
function useWriters(on: boolean, project: Project | null, job: Ctx['job'], health: Ctx['health']) {
  const { data: writers, error, retry } = useLoad<Writers>(on && project ? `/projects/${project.id}/writers` : null, `${project?.state}:${job?.status}:${Object.keys(project?.reviews ?? {}).length}`)
  const live = health.providers.filter((x) => x.available)
  const reviewed = Object.values(project?.reviews ?? {}).some((r) => r.status === 'decided')
  // TraceForge's own wording is usable until its questions were reviewed; a model, once the server has checked it fits
  const usable = (id: string) => id === 'template' ? (writers ? !writers.template?.problem : !reviewed) : Boolean(writers?.[id]) && !writers?.[id]?.problem && live.find((x) => x.id === id)?.left !== 0
  const none = Boolean(writers) && !usable('template') && !live.some((x) => usable(x.id))
  const why = [
    ...(writers?.template?.problem ? ['TraceForge’s own wording would build the same questions again.'] : []),
    ...new Set(live.map((x) => writers?.[x.id]?.problem ?? (x.left === 0 ? `${x.label} has no runs left today.` : null)).filter((x): x is string => Boolean(x))),
    ...(live.length ? [] : ['No model is set up on this server.']),
  ].join(' ')
  return { writers, live, usable, none, why, error, retry }
}

export function BuildStep({ project, health, job, past, by, setBy, run, busy, accept, go, ahead }: Ctx) {
  const [chosen, setWriter] = useState<string | null>(null)
  const [consent, setConsent] = useState(false)
  const { data: items } = useLoad<Items>(past && project?.items_id ? `/projects/${project.id}/items` : null, project?.items_id)
  const building = job?.kind === 'build' && job.status === 'running'
  const [confirm, setConfirm] = useState(false)
  const { writers, live, usable, none, error: unchecked, retry: checkAgain } = useWriters(!past && !building, project, job, health)
  const writer = chosen ?? (usable('template') ? 'template' : live.find((x) => usable(x.id))?.id ?? 'template')
  const blocked = !usable(writer)
  if (!project) return null
  if (past) {
    if (!items) return <Thinking about="items" />
    return <><Built items={items} /><Actions><Button onClick={() => go(99)} icon={<ArrowRight aria-hidden="true" />}>{ahead}</Button></Actions></>
  }
  const isBuild = job?.kind === 'build'
  const events = isBuild ? job.events.filter((e) => e.kind === 'phase') : []
  const now = events.at(-1)?.name
  const total = events.find((e) => e.name === 'describe')?.total
  if (isBuild && job.status === 'running') {
    const at = PHASES.findIndex(([k]) => k === now)
    return (
      <>
        <ol className="phases">{PHASES.map(([k, t], i) => <li key={k} className={i < at ? 'done' : i === at ? 'now' : ''}><i aria-hidden="true" /><span>{t}{k === 'describe' && total ? ` (${total} episodes)` : ''}</span></li>)}</ol>
        <Thinking about={now} elapsed={job.elapsed} />
        <Actions><Button kind="quiet" onClick={() => api(`/projects/${project.id}/job/cancel`, {}).catch(() => undefined)}>Stop</Button></Actions>
      </>
    )
  }
  const p = health.providers.find((x) => x.id === writer)
  const est = writers?.[writer] ?? null
  const paidAdmin = Boolean(health.admin.until) && writer === 'openai'
  const remote = Boolean(p && p.id !== 'local')
  return (
    <>
      {isBuild && job.status !== 'done' && <Banner tone={job.status === 'failed' ? 'problem' : 'note'} title={job.status === 'failed' ? 'The build did not finish' : 'Build stopped'} lines={[job.error ?? '', job.error?.includes('limit on this dataset') ? 'Choose another writer to go on.' : 'What was finished is kept, so you can continue.']} />}
      {unchecked.length > 0 && <Failed lines={unchecked} retry={checkAgain} />}
      <div className="choices" role="radiogroup" aria-label="Who describes the data">
        <Choice on={!none && writer === 'template'} disabled={!usable('template')} pick={() => setWriter('template')} title="TraceForge’s own wording" note={writers?.template?.problem ?? 'Plain sentences from the record. No model is called.'} tag={usable('template') ? 'Any size' : undefined} />
        {live.map((x) => {
          const w = writers?.[x.id]
          return <Choice key={x.id} on={writer === x.id} disabled={!w || Boolean(w.problem) || x.left === 0} pick={() => { setWriter(x.id); setConsent(false) }} title={x.label}
            note={!w ? 'Checking whether it fits.' : w.problem ?? `Live, on ${x.host}.${w.usd ? ` About $${Math.max(0.01, w.usd).toFixed(2)}.` : ''}`} tag={w && !w.problem && x.left !== null ? `${x.left} left today` : undefined} />
        })}
      </div>
      {remote && p && <Tick checked={consent} onChange={setConsent}><strong>I agree to send the public part of every record to {p.host}.</strong> Sealed answers are never sent.</Tick>}
      {none ? <p className="quiet">No writer can build different questions here now. Each one above says why.</p> : <>
      {!by.trim() && <NameField by={by} setBy={setBy} />}
      <Actions><Button busy={busy} disabled={!by.trim() || blocked || (remote && !consent)} icon={<Lock aria-hidden="true" />} onClick={async () => {
        if (paidAdmin) { setConfirm(true); return }  // the admin's own paid build: the estimate first
        const r = await run(() => api<Project>(`/projects/${project.id}/build`, { by, writer, consent }))
        if (r) accept(r)
      }}>Seal and build</Button></Actions></>}
      {paidAdmin && est && (
        <Dialog open={confirm} title="Start a paid build?" onClose={() => setConfirm(false)} actions={<>
          <Button kind="quiet" onClick={() => setConfirm(false)}>Cancel</Button>
          <Button busy={busy} onClick={async () => {
            const r = await run(() => api<Project>(`/projects/${project.id}/build`, { by, writer, consent, confirmed: true }))
            setConfirm(false)
            if (r) accept(r)
          }}>Start the build</Button>
        </>}>
          <p>{p?.label} will describe every episode. This costs about <strong>${Math.max(0.01, est.usd ?? 0).toFixed(2)}</strong>, at most <strong>${Math.min((est.usd ?? 0) * 2, est.cap ?? 0).toFixed(2)}</strong>: the run stops at ${(est.cap ?? 0).toFixed(0)}. It is spent from the admin budget of ${health.admin.daily_usd.toFixed(0)} a day.</p>
        </Dialog>
      )}
    </>
  )
}

/** The reference answer, a few lines at first. */
function SealedAnswer({ text, cut }: { text: string; cut: boolean }) {
  const [all, setAll] = useState(false)
  const long = text.length > 220 || text.split('\n').length > 4
  return (
    <>
      <p className={`ex-a ${long && !all ? 'clamp-4' : ''}`}>{text}{all && cut ? '…' : ''}</p>
      {long && <button type="button" className="text-btn ex-more" aria-expanded={all} onClick={() => setAll(!all)}>{all ? 'Show less' : 'Show all'}</button>}
    </>
  )
}

function SealHelp({ items }: { items: Items }) {
  const f = items.facts
  return (
    <InfoTip title="Public and sealed facts" label="What public and sealed facts mean">
      <p><strong>Public facts</strong> are what a model answering a question may see: each episode’s record up to its cut, and the descriptions written from it. An episode used only for other kinds of question has no cut, so all of it is public.</p>
      <p><strong>Sealed facts</strong> are held back: the later part of each episode that has predictive or counterfactual questions{items.reruns > 0 ? ', and every re-run, which is sealed whole' : ''}. The model that writes the descriptions never sees them, and they are kept only in the private half of the package.</p>
      <p><strong>Why:</strong> predictive and counterfactual answers are built from sealed facts, so a model cannot read the answer from what it is shown, as an exam paper is public while the answer key stays locked in the teacher’s drawer. Direct and clarification answers are read from public facts on purpose, and an explanation shows its comparison.</p>
      <p><strong>At Gate 3:</strong> a question that gives a sealed fact away is a material error, “future leakage” in the review’s rubric.</p>
      {f && (
        <div className="seal-ex">
          <p className="quiet">From this dataset, a {FAMILIES[f.family as keyof typeof FAMILIES].name.toLowerCase()} question about {f.public.episode}:</p>
          <p><span className="seal-tag">Public</span>{f.public.label}</p>
          <p><span className="seal-tag is-sealed"><Lock aria-hidden="true" />Sealed</span>{f.sealed.label}{f.sealed.episode !== f.public.episode ? <> ({f.sealed.episode})</> : null}</p>
        </div>
      )}
      <p className="quiet">The sealed count covers the held-back parts of {items.cut_episodes.toLocaleString()} {items.cut_episodes === 1 ? 'episode' : 'episodes'}{items.reruns > 0 ? `; the ${items.reruns} re-runs are sealed too but not counted in it` : ''}.</p>
    </InfoTip>
  )
}

function Built({ items }: { items: Items }) {
  return (
    <>
      <SealHelp items={items} />
      <div className="seal-bar">
        <div style={{ flexGrow: items.public_facts }}><strong>{items.public_facts.toLocaleString()}</strong><span>public facts</span></div>
        <div style={{ flexGrow: items.private_facts }} className="is-sealed"><Lock aria-hidden="true" /><strong>{items.private_facts.toLocaleString()}</strong><span>sealed</span></div>
      </div>
      <ul className="ex-cards">
        {Object.entries(items.counts).map(([f, c]) => {
          const ex = items.examples[f]
          return (
            <li key={f} className="ex-card">
              <div className="ex-head"><strong>{FAMILIES[f as keyof typeof FAMILIES].name}</strong><small>{c.items} {c.items === 1 ? 'question' : 'questions'}</small></div>
              {ex && (
                <>
                  <p className="ex-label">Example question <span>about {ex.episode}</span></p>
                  <p className="ex-q">{ex.question}</p>
                  <div className="ex-answer">
                    <p className="ex-label"><Lock aria-hidden="true" />Its answer <span>the reference answer, kept in the private half</span></p>
                    <SealedAnswer text={ex.answer} cut={ex.answer_cut} />
                  </div>
                </>
              )}
            </li>
          )
        })}
      </ul>
      {items.sentences.length > 0 && <More label={`How the data is described (${items.accepted} of ${items.episodes} episodes accepted)`}><ul className="dash">{items.sentences.map((s, i) => <li key={i}>{s}</li>)}</ul></More>}
      {items.skips.length > 0 && <More label="Episodes that gave no question"><ul className="dash">{items.skips.map((s, i) => <li key={i}><strong>{FAMILIES[s.family as keyof typeof FAMILIES].name}</strong>: {s.reason}</li>)}</ul></More>}
    </>
  )
}

/* ------------------------------------------------------------------ 7. Gate 3 */

export function Gate3Step(ctx: Ctx) {
  const { project, health, past, by, setBy, run, busy, accept, go, ahead, refresh } = ctx
  const openId = project?.open_review ?? null
  const route = openId ? project?.reviews?.[openId]?.route : null
  // the newest item set's decision: after a rebuild, the new questions are reviewed afresh
  const decided = Object.entries(project?.reviews ?? {}).filter(([, r]) => r.status === 'decided' && r.current).map(([k]) => k).at(-1) ?? null
  const { data: packet, error, retry } = useLoad<Packet>(openId && route === 'self-attested' ? `/projects/${project!.id}/review` : null, openId)
  const { data: decision } = useLoad<Decision | null>(!openId && decided ? `/projects/${project!.id}/decision` : null, decided)
  const { data: items } = useLoad<Items>(!openId && !decided && project?.items_id ? `/projects/${project.id}/items` : null, project?.items_id)
  const [how, setHow] = useState<'self' | 'designated'>('self')
  const [reviewer, setReviewer] = useState('')
  const [per, setPer] = useState(2)
  const [code, setCode] = useState('')
  const [made, setMade] = useState<{ link: string; emailed: boolean; expires?: string; email_problem?: string } | null>(null)
  const [attest, setAttest] = useState(false)
  const [note, setNote] = useState('')
  const [html, setHtml] = useState<string | null>(null)
  const [anchor, setAnchor] = useState<string | undefined>()
  const [pull, setPull] = useState(false)
  // emailing is for the site's hosts: an admin visitor, or anyone who types the admin password
  const sending = how === 'designated' && health.email && (Boolean(health.admin.until) || code.trim() !== '')
  if (!project) return null

  if (!openId && decided) {
    if (!decision) return <Thinking about="check" />
    return (
      <>
        <DecisionCard d={decision} />
        {past ? <Actions><Button onClick={() => go(99)} icon={<ArrowRight aria-hidden="true" />}>{ahead}</Button></Actions>
          : project.state === 'needs_revision' ? <Actions><Button busy={busy} disabled={!by.trim()} onClick={async () => { const p = await run(() => api<Project>(`/projects/${project.id}/reopen`, { by })); if (p) accept(p) }}>Reopen the reading</Button></Actions>
          : decision.families.some((f) => f.outcome === 'regenerate') ? <><h2 className="or">Build new questions with another writer</h2><BuildStep {...ctx} past={false} /></>
          : <Banner tone="note" title="No type can be rebuilt again" lines={['Each one failed again after its one rebuild, so there is nothing to package.']} />}
      </>
    )
  }

  if (openId && route === 'designated-reviewer')
    return (
      <>
        <Banner tone="good" title="Waiting for your reviewer" lines={['You can close this page. It updates when they decide.']} />
        {made && (
          <div className="link-box">
            {made.emailed ? <p>The link was emailed to your reviewer.</p>
              : !made.email_problem && <Banner tone="caution" title="Nothing was emailed" lines={['Copy the link and send it to your reviewer yourself.']} />}
            {made.email_problem && <Banner tone="caution" lines={[made.email_problem]} />}
            <p>This link is shown once. It works for {health.limits.review_days} days.</p>
            <code>{made.link}</code>
            <CopyButton text={made.link} label="Copy the link" />
          </div>
        )}
        <Actions>
          <Button kind="quiet" onClick={() => setPull(true)}>Withdraw the review</Button>
          <Button kind="quiet" onClick={() => void refresh()}>Check now</Button>
        </Actions>
        <Withdraw open={pull} close={() => setPull(false)} ctx={ctx} />
      </>
    )

  if (openId) {
    if (error.length) return <Failed lines={error} retry={retry} />
    if (!packet) return <Thinking about="document" />
    return (
      <>
        <Judge packet={packet} openPacket={async (at) => {
          setAnchor(at)
          const res = await fetch(`/api/projects/${project.id}/review/packet.html`)
          if (res.ok) setHtml(await res.text())
        }} finish={(marks) => (
          <div className="finish">
            {!by.trim() && <NameField by={by} setBy={setBy} />}
            <label className="field"><span>Note (optional)</span><textarea className="input" maxLength={2000} value={note} onChange={(e) => setNote(e.target.value)} /></label>
            <Tick checked={attest} onChange={setAttest}><strong>{packet.attestation}</strong> The package records it as self-attested.</Tick>
            <Button busy={busy} disabled={!attest || !by.trim()} onClick={async () => {
              const p = await run(() => api<Project>(`/projects/${project.id}/gate3`, { ...marks, by, note: note.trim() || null, attest }))
              if (p) accept(p)
            }}>Record my decision</Button>
          </div>
        )} />
        <div className="quiet end"><button type="button" className="text-btn" onClick={() => setPull(true)}>Withdraw this review</button></div>
        <Withdraw open={pull} close={() => setPull(false)} ctx={ctx} />
        <Dialog open={html !== null} wide title="Full review packet" onClose={() => setHtml(null)}>{html !== null && <PacketFrame html={html} anchor={anchor} />}</Dialog>
      </>
    )
  }

  return (
    <>
      {items && <More label={`${items.total.toLocaleString()} questions built`} open><Built items={items} /></More>}
      <div className="choices" role="radiogroup" aria-label="Who reviews">
        <Choice on={how === 'self'} pick={() => setHow('self')} title="I will decide now" note="Recorded as self-attested, in place of an expert." />
        <Choice on={how === 'designated'} pick={() => setHow('designated')} title="Send it to an expert" note="They get a private link. Only they can decide." />
      </div>
      {how === 'designated' && (
        <div className="up-form">
          <label className="field"><span>Reviewer’s email</span><input className="input" type="email" autoComplete="off" value={reviewer} maxLength={200} onChange={(e) => setReviewer(e.target.value)} /><small>{sending
            ? 'We email them the private link. It is also shown here, so you can copy it.'
            : health.email ? 'Without the admin password, nothing is emailed: you copy the link and send it yourself.' : 'This server does not send email, so you copy the link and send it yourself.'}</small></label>
          {health.email && !health.admin.until && <label className="field"><span>Admin password (optional)</span><input className="input" type="password" autoComplete="off" value={code} onChange={(e) => setCode(e.target.value)} /><small>Only the site’s hosts can have the link emailed.</small></label>}
        </div>
      )}
      <label className="field narrow"><span>Questions per family</span>
        <select className="input" value={per} onChange={(e) => setPer(Number(e.target.value))}>{[1, 2, 5, 10].map((n) => <option key={n} value={n}>{n}{n === 10 ? ' (standard)' : n === 2 ? ' (quick)' : ''}</option>)}</select></label>
      {!by.trim() && <NameField by={by} setBy={setBy} />}
      <Actions>
        <Button kind="quiet" onClick={() => go(5)}>Back</Button>
        <Button busy={busy} disabled={!by.trim() || (how === 'designated' && !/^\S+@\S+\.\S+$/.test(reviewer))} icon={how === 'self' ? <Page aria-hidden="true" /> : sending ? <Mail aria-hidden="true" /> : <ArrowRight aria-hidden="true" />} onClick={async () => {
          const p = await run(() => api<Project & { review_made: { link: string | null; emailed: boolean; email_problem?: string } }>(`/projects/${project.id}/review`, { by, route: how, reviewer: how === 'designated' ? reviewer.trim() : null, per_family: per, send_email: sending, host_code: sending ? code : '' }))
          if (p) { if (p.review_made.link) setMade({ ...p.review_made, link: p.review_made.link }); accept(p) }
        }}>{how === 'self' ? 'Open the packet' : sending ? 'Send to the expert' : 'Create the link'}</Button>
      </Actions>
    </>
  )
}

function Withdraw({ open, close, ctx }: { open: boolean; close: () => void; ctx: Ctx }) {
  const [why, setWhy] = useState('')
  return (
    <Dialog open={open} title="Withdraw the review?" onClose={close} actions={<><Button kind="quiet" onClick={close}>Keep it open</Button><Button busy={ctx.busy} disabled={!why.trim() || !ctx.by.trim()} onClick={async () => {
      const p = await ctx.run(() => api<Project>(`/projects/${ctx.project!.id}/review/withdraw`, { by: ctx.by, note: why }))
      close()
      if (p) ctx.accept(p)
    }}>Withdraw</Button></>}>
      <p>The link stops working. Judgments that were not submitted are not kept.</p>
      <label className="field"><span>Why?</span><input className="input" value={why} maxLength={500} onChange={(e) => setWhy(e.target.value)} /></label>
    </Dialog>
  )
}

/* ------------------------------------------------------------------ 8. package */

const list = (fs: { family: string }[]) => fs.map((f) => FAMILIES[f.family as keyof typeof FAMILIES].name).join(', ')

/** What a rebuild does, said before one is started. */
function RebuildNote({ again, made }: { again: string; made: boolean }) {
  return <Banner tone="note" lines={[
    `A rebuild makes a new set of questions for every approved type, not only ${again}. The new set is reviewed again in full, so a type that passed this time can fail next time.`,
    'The package is always made from the newest set and its review. A type that fails again after its rebuild is left out.',
    ...(made ? ['After a rebuild this page shows only the new set’s package, so download this one first if you want to keep it.'] : []),
  ]} />
}

export function PackageStep(ctx: Ctx) {
  const { project, job, by, setBy, run, busy, accept } = ctx
  // only a package of the newest questions is theirs; one from an earlier set is kept on record only
  const made = Object.entries(project?.packages ?? {}).filter(([, k]) => k.current).map(([k]) => k).at(-1) ?? null
  const { data: info, error, retry } = useLoad<PackageInfo>(made ? `/projects/${project!.id}/package` : null, made)
  const { data: decision } = useLoad<Decision | null>(project ? `/projects/${project.id}/decision` : null, `${made}:${project?.items_id}`)
  const rebuildFailed = job?.kind === 'build' && (job.status === 'failed' || job.status === 'stopped')
  const [next, setNext] = useState<'package' | 'rebuild'>(rebuildFailed ? 'rebuild' : 'package')
  const [sheet, setSheet] = useState(false)
  const { none, why } = useWriters(Boolean(decision?.families.some((f) => f.outcome === 'regenerate')), project, job, ctx.health)
  if (!project) return null
  const isPack = job?.kind === 'package'
  if (isPack && job.status === 'running') return <Thinking about="package" elapsed={job.elapsed} />
  // types sent for a rebuild may get one more chance; a type already left out may not
  const again = decision?.families.filter((f) => f.outcome === 'regenerate') ?? []
  const kept = decision?.families.filter((f) => f.outcome === 'passed') ?? []
  const out = decision?.families.filter((f) => f.outcome !== 'passed') ?? []
  const rebuild = <BuildStep {...ctx} past={false} />
  if (!made)
    return (
      <>
        {isPack && job.status === 'failed' && <Banner tone="problem" title="The package was not made" lines={[job.error ?? '']} />}
        {decision && <DecisionCard d={decision} />}
        {again.length > 0 && (
          <div className="choices" role="radiogroup" aria-label="What to do next">
            <Choice group="next" on={next === 'package'} pick={() => setNext('package')} title="Make the package now"
              note={`It holds ${list(kept)}. ${list(out)} ${out.length === 1 ? 'is' : 'are'} left out.`} />
            <Choice group="next" on={next === 'rebuild' && !none} disabled={none} pick={() => setNext('rebuild')} title="Build new questions with another writer"
              note={none ? why : `Another chance for ${list(again)}, then a new review.`} />
          </div>
        )}
        {again.length > 0 && next === 'rebuild' && !none ? <><RebuildNote again={list(again)} made={false} />{rebuild}</> : (
          <>
            {!by.trim() && <NameField by={by} setBy={setBy} />}
            <Actions><Button busy={busy} disabled={!by.trim()} icon={<ArrowRight aria-hidden="true" />} onClick={async () => { const p = await run(() => api<Project>(`/projects/${project.id}/package`, { by })); if (p) accept(p) }}>Make the package</Button></Actions>
          </>
        )}
      </>
    )
  if (error.length) return <Failed lines={error} retry={retry} />
  if (!info) return <Thinking about="package" />
  return (
    <>
      <motion.div className="stamp" initial={{ opacity: 0, transform: 'scale(0.97)' }} animate={{ opacity: 1, transform: 'scale(1)' }} transition={{ duration: 0.45, ease: [0.23, 1, 0.32, 1] }}>
        <svg viewBox="0 0 160 160" aria-hidden="true">
          <path d="M22 38H138M74 38V124M74 83H128" fill="none" stroke="#F8F6F5" strokeWidth="13" strokeLinecap="square" />
          <motion.path d="M22 38H74V83H128" fill="none" stroke="#B0A4A4" strokeWidth="3.5" strokeLinecap="round" strokeLinejoin="round" initial={{ pathLength: 0 }} animate={{ pathLength: 1 }} transition={{ duration: 0.9, delay: 0.25, ease: [0.77, 0, 0.175, 1] }} />
        </svg>
        <div><strong>{info.items.toLocaleString()} questions, {info.status}</strong><span>{info.id}</span><span>Made by TraceForge {info.stamp}</span></div>
      </motion.div>
      <div className="halves">
        {(['public', 'private'] as const).map((h) => (
          <div key={h}>
            <h2>{h === 'public' ? 'Public half' : <><Lock aria-hidden="true" />Private half</>}</h2>
            <p>{h === 'public' ? 'Questions, episodes, receipts and a datasheet. Safe to share under the data’s license.' : 'Reference answers, what was held back, and who decided. Keep it apart.'}</p>
            <a className={`btn ${h === 'public' ? 'btn-primary' : 'btn-quiet'}`} href={`/api/projects/${project.id}/package/${h}.zip`}><span className="btn-label">Download<Download aria-hidden="true" /></span></a>
            <More label={`${info.halves[h].length} files`}><ul className="files-mini">{info.halves[h].map((f) => <li key={f.path}><span>{f.path}</span><small>{fmtSize(f.size)}</small></li>)}</ul></More>
          </div>
        ))}
      </div>
      {decision && <More label="The decision"><DecisionCard d={decision} /></More>}
      <Actions><Button kind="quiet" icon={<Page aria-hidden="true" />} onClick={() => setSheet(true)}>Read the datasheet</Button></Actions>
      {again.length > 0 && <More label={`Build new questions with another writer, for ${list(again)}`} open={rebuildFailed}>{none ? <p className="quiet">{why}</p> : <><RebuildNote again={list(again)} made />{rebuild}</>}</More>}
      <Dialog wide open={sheet} title="Datasheet" onClose={() => setSheet(false)}><pre className="datasheet">{info.datasheet}</pre></Dialog>
    </>
  )
}
