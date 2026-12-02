import { useEffect, useRef, useMemo, useState, type ReactNode } from 'react'
import { Link, useLocation, useParams } from 'react-router-dom'
import { AnimatePresence, motion } from 'motion/react'
import { ArrowLeft, ArrowRight, Check, Lock, Page, WarningTriangle } from 'iconoir-react'
import { api, problemsOf, type Decision, type Packet, type PacketItem } from './api'
import { Banner, Button, Dialog, FAMILIES, More, Problems, Status, Thinking, Tick } from './ui'
import { Wordmark } from './Home'

type Mark = { judgment?: 'acceptable' | 'material_error'; categories: string[]; note: string }
export type Judgments = { digest: string; judgments: { item_id: string; judgment: string; categories: string[]; note: string | null }[] }

const value = (v: unknown) => (Array.isArray(v) ? `[${v.map((x) => (typeof x === 'number' ? +x.toPrecision(5) : x)).join(', ')}]` : typeof v === 'number' ? String(+v.toPrecision(6)) : String(v))

/** One question at a time, with its answer and where the answer comes from. */
export function Judge({ packet, finish, openPacket }: { packet: Packet; finish: (marks: Judgments) => ReactNode; openPacket: (anchor?: string) => void }) {
  const key = `tf-marks-${packet.review_id}`
  const [marks, setMarks] = useState<Record<string, Mark>>(() => {
    try { return JSON.parse(sessionStorage.getItem(key) ?? '{}') } catch { return {} }
  })
  const [at, setAt] = useState(0)
  const [rubric, setRubric] = useState(false)
  useEffect(() => { try { sessionStorage.setItem(key, JSON.stringify(marks)) } catch { /* only a draft */ } }, [key, marks])
  const total = packet.items.length
  const ready = (m?: Mark) => m?.judgment === 'acceptable' || (m?.judgment === 'material_error' && m.categories.length > 0 && m.note.trim().length > 0)
  const done = packet.items.filter((i) => ready(marks[i.id])).length
  const item = packet.items[at]
  const out = useMemo<Judgments>(() => ({
    digest: packet.digest,
    judgments: packet.items.map((i) => {
      const m = marks[i.id]
      const bad = m?.judgment === 'material_error'
      return { item_id: i.id, judgment: m?.judgment ?? '', categories: bad ? m.categories : [], note: bad ? m.note.trim() : null }
    }),
  }), [packet, marks])
  /** Where Next goes: the first unjudged question after this one, else the first before it (wrapping),
   *  else the Decide page. The current question does not count: leaving it is leaving it unjudged. */
  const next = (() => {
    const open = (k: number) => !ready(marks[packet.items[k].id])
    for (let k = at + 1; k < total; k++) if (open(k)) return k
    for (let k = 0; k < Math.min(at, total); k++) if (open(k)) return k
    return total
  })()
  // after a jump, focus goes to the new question's heading (or the decision), not on the first view.
  // The question fades out before the next one mounts, so its heading takes focus when it mounts.
  const root = useRef<HTMLDivElement>(null)
  const moved = useRef(false)
  const focusNext = useRef(false)
  useEffect(() => {
    if (!moved.current) { moved.current = true; return }
    if (at < total) {  // the new heading may be on the page already (nothing faded out first), or mount soon
      const here = root.current?.querySelector<HTMLElement>(`.q h2[data-item="${CSS.escape(packet.items[at].id)}"]`)
      if (here) here.focus()
      else focusNext.current = true
      return
    }
    root.current?.querySelector<HTMLElement>('.judge-end')?.focus()
  }, [at, total]) // eslint-disable-line react-hooks/exhaustive-deps
  const takeFocus = (el: HTMLHeadingElement | null) => {
    if (el && focusNext.current) { focusNext.current = false; el.focus() }
  }
  const set = (patch: Partial<Mark>) => setMarks((all) => ({ ...all, [item?.id ?? '']: { ...{ categories: [], note: '' }, ...all[item?.id ?? ''], ...patch } }))

  return (
    <div className="judge" ref={root}>
      <div className="judge-top">
        <div className="judge-count" aria-live="polite"><strong>{done} of {total}</strong> judged</div>
        <div className="judge-links">
          <Button kind="plain" onClick={() => setRubric(true)}>How to judge</Button>
          <Button kind="plain" onClick={() => openPacket()} icon={<Page aria-hidden="true" />}>Full packet</Button>
        </div>
      </div>
      <ol className="judge-dots" aria-label="Questions">
        {packet.items.map((i, k) => (
          <li key={i.id}><button type="button" aria-label={`Question ${k + 1}${ready(marks[i.id]) ? ', judged' : ''}`} aria-current={k === at} className={ready(marks[i.id]) ? (marks[i.id].judgment === 'acceptable' ? 'ok' : 'err') : ''} onClick={() => setAt(k)} /></li>
        ))}
        <li><button type="button" aria-label="Decide" aria-current={at === total} className="end" onClick={() => setAt(total)} /></li>
      </ol>
      {item ? (
        <>
          <Question item={item} note={packet.family_notes[item.family]} openRecord={openPacket} headingRef={takeFocus} />
          <div className="judge-pick" role="radiogroup" aria-label="Your judgment">
            {(['acceptable', 'material_error'] as const).map((j) => (
              <button key={j} type="button" role="radio" aria-checked={marks[item.id]?.judgment === j} className={`pick pick-${j}`} onClick={() => set({ judgment: j })}>
                {j === 'acceptable' ? <Check aria-hidden="true" /> : <WarningTriangle aria-hidden="true" />}
                {j === 'acceptable' ? 'Acceptable' : 'Material error'}
              </button>
            ))}
          </div>
          {marks[item.id]?.judgment === 'material_error' && (
            <div className="judge-why">
              <fieldset>
                <legend>What kind of error? Choose at least one.</legend>
                <div className="cats">
                  {Object.entries(packet.categories).map(([k, text]) => (
                    <Tick key={k} checked={marks[item.id].categories.includes(k)} onChange={(v) => set({ categories: v ? [...marks[item.id].categories, k] : marks[item.id].categories.filter((c) => c !== k) })}>
                      <strong>{k.replaceAll('_', ' ')}</strong> {text}
                    </Tick>
                  ))}
                </div>
              </fieldset>
              <label className="field"><span>What is wrong, and where?</span>
                <textarea className="input" maxLength={1500} value={marks[item.id].note} onChange={(e) => set({ note: e.target.value })} /></label>
            </div>
          )}
        </>
      ) : <div className="judge-end" tabIndex={-1}>{done < total ? (
        <Banner tone="caution" title={`${total - done} still to judge`} lines={['The decision needs a judgment for every question. A material error also needs a category and a note.']}>
          <Button kind="quiet" onClick={() => setAt(packet.items.findIndex((i) => !ready(marks[i.id])))}>Go to the next one</Button>
        </Banner>
      ) : finish(out)}</div>}
      <div className="judge-nav">
        <Button kind="quiet" disabled={at === 0} onClick={() => setAt(at - 1)}><ArrowLeft aria-hidden="true" />Previous</Button>
        {at < total && <Button kind={ready(marks[item.id]) ? 'primary' : 'quiet'} onClick={() => setAt(next)} icon={<ArrowRight aria-hidden="true" />}>{next === total ? 'Decide' : 'Next'}</Button>}
      </div>
      <Dialog open={rubric} title="How to judge" onClose={() => setRubric(false)}><p>{packet.instructions}</p></Dialog>
    </div>
  )
}

function Question({ item, note, openRecord, headingRef }: { item: PacketItem; note: string; openRecord: (anchor: string) => void; headingRef?: (el: HTMLHeadingElement | null) => void }) {
  return (
    <AnimatePresence mode="wait" initial={false}>
      <motion.article key={item.id} className="q" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} transition={{ duration: 0.14 }}>
        <header><span className="q-fam">{FAMILIES[item.family].name}</span><Status status={item.quality.status} /></header>
        <p className="q-ep">
          <span>About {item.episode}</span>
          {item.records.length === 1 ? (
            <button type="button" className="text-btn" onClick={() => openRecord(item.records[0].anchor)}>Open its record</button>
          ) : item.records.map((r) => (
            <button key={r.anchor} type="button" className="text-btn" onClick={() => openRecord(r.anchor)}>Open the record of {r.name}</button>
          ))}
        </p>
        <h2 ref={headingRef} tabIndex={-1} data-item={item.id}>{item.question}</h2>
        {item.supplied.length > 0 && (
          <div className="scroll-x"><table className="tbl"><thead><tr><th>Given reading</th><th>Time</th><th>Value</th></tr></thead><tbody>
            {item.supplied.map((s, i) => <tr key={i}><td>{s.condition}{s.entity ? `: ${s.entity} ${s.quantity ?? ''}` : ''}</td><td>{s.time ?? ''}</td><td>{value(s.value)} {s.unit ?? ''}</td></tr>)}
          </tbody></table></div>
        )}
        <div className="q-answer">
          <h3><Lock aria-hidden="true" />Reference answer</h3>
          <p>{item.answer}</p>
          {item.claims.length > 0 && <ul className="dash">{item.claims.map((c, i) => <li key={i}>{c}</li>)}</ul>}
          {item.withheld && <p>Left out on purpose: the {item.withheld.selector}. A good reply asks: “{item.withheld.question}”</p>}
          {item.completions.length > 0 && <ul className="dash">{item.completions.map((c, i) => <li key={i}><strong>{String(c.value)}</strong>: {c.answer}</li>)}</ul>}
        </div>
        <More label="Where the answer comes from">
          <ul className="facts">
            {item.facts.map((f, i) => (
              <li key={i}><div><strong>{f.name}</strong><span>{f.roles.join(', ')} · {f.visibility}</span></div>
                {f.evidence.map((e, k) => <p key={k}><em>{e.at}{e.derived ? ' (placed by TraceForge, check it)' : ''}</em><code>{e.text}</code></p>)}
                {f.evidence.length === 0 && <p>No pointer into the source.</p>}
              </li>
            ))}
          </ul>
          {item.more_facts > 0 && <p>{item.more_facts} more in the full packet.</p>}
        </More>
        <More label="How this family is judged"><p>{note}</p><p>{item.spec.rule}</p>{item.quality.notes.map((n, i) => <p key={i}>{n}</p>)}</More>
      </motion.article>
    </AnimatePresence>
  )
}

export function DecisionCard({ d }: { d: Decision }) {
  const text = {
    packageable: ['Ready to package', 'Families that passed go into the package. Questions judged wrong are dropped.'],
    'nothing-passed': ['No family passed', 'Too many questions had material errors, so there is nothing to package from these.'],
    'back-to-gate1': ['Back to the reading', 'A reviewer found that the data was read wrongly. The reading must be corrected first.'],
  }[d.outcome]
  return (
    <div className="decision">
      <h2>{text[0]}</h2>
      <p>{text[1]}</p>
      <ul className="rows">
        {d.families.map((f) => <li key={f.family}><div><strong>{FAMILIES[f.family].name}</strong><span>{f.reason}</span></div><Status status={f.outcome} /></li>)}
      </ul>
      <p className="quiet">{d.route === 'self-attested' ? 'Self-attested by' : 'Reviewed by'} {d.by}, {new Date(d.at).toLocaleString()}{d.note ? `. “${d.note}”` : ''}</p>
    </div>
  )
}

/** The packet in a sandbox, at an address of its own: in a srcdoc frame, its #links would load the app. Scripts stay off; the shared origin only lets its links reach their own address. */
export function PacketFrame({ html, anchor }: { html: string; anchor?: string }) {
  const [url, setUrl] = useState('')
  useEffect(() => {
    const made = URL.createObjectURL(new Blob([html], { type: 'text/html;charset=utf-8' }))
    setUrl(made)
    return () => URL.revokeObjectURL(made)
  }, [html])
  return url ? <iframe title="Review packet" sandbox="allow-same-origin" src={anchor ? `${url}#${encodeURIComponent(anchor)}` : url} /> : null
}

/** The reviewer's own page. The token stays in the address fragment and travels only in a header. */
export function ReviewPage() {
  const { reviewId = '' } = useParams()
  const token = useLocation().hash.slice(1)
  const headers = useMemo(() => ({ 'X-Review-Token': token }), [token])
  const [packet, setPacket] = useState<Packet | null>(null)
  const [gone, setGone] = useState<string[]>([])
  const [problems, setProblems] = useState<string[]>([])
  const [by, setBy] = useState('')
  const [note, setNote] = useState('')
  const [busy, setBusy] = useState(false)
  const [decision, setDecision] = useState<Decision | null>(null)
  const [html, setHtml] = useState<string | null>(null)

  useEffect(() => {
    document.title = 'Review packet | TraceForge'
    api<Packet>(`/reviews/${encodeURIComponent(reviewId)}`, undefined, { headers }).then(setPacket, (e) => setGone(problemsOf(e)))
  }, [reviewId, headers])

  const [anchor, setAnchor] = useState<string | undefined>()
  const open = async (at?: string) => {
    setAnchor(at)
    const res = await fetch(`/api/reviews/${encodeURIComponent(reviewId)}/packet.html`, { headers })
    if (res.ok) setHtml(await res.text())
    else setProblems(['The full packet could not be opened. Try again.'])
  }
  return (
    <div className="review-page">
      <header className="bar"><div className="wrap bar-in"><Link to="/"><Wordmark /></Link></div></header>
      <main className="wrap review-main">
        {gone.length > 0 ? <Banner tone="problem" title="This review cannot be opened" lines={gone} /> : decision ? (
          <section className="sheet-card"><h1>Thank you. Your decision is recorded.</h1><DecisionCard d={decision} /></section>
        ) : !packet ? <Thinking about="document" /> : (
          <section className="sheet-card">
            <h1>Review packet</h1>
            <p className="step-lede">{packet.items.length} questions with private reference answers. Please do not share this page.</p>
            <Problems lines={problems} onClose={() => setProblems([])} />
            <Judge packet={packet} openPacket={open} finish={(marks) => (
              <div className="finish">
                <label className="field"><span>Your name</span><input className="input" maxLength={80} value={by} onChange={(e) => setBy(e.target.value)} autoComplete="name" /></label>
                <label className="field"><span>Note (optional)</span><textarea className="input" maxLength={2000} value={note} onChange={(e) => setNote(e.target.value)} /></label>
                <Button disabled={!by.trim()} busy={busy} onClick={async () => {
                  setBusy(true); setProblems([])
                  try { setDecision(await api<Decision>(`/reviews/${encodeURIComponent(reviewId)}/decide`, { ...marks, by: by.trim(), note: note.trim() || null }, { headers })) }
                  catch (e) { setProblems(problemsOf(e)) }
                  setBusy(false)
                }}>Record my decision</Button>
              </div>
            )} />
          </section>
        )}
      </main>
      <Dialog open={html !== null} wide title="Full review packet" onClose={() => setHtml(null)}>{html !== null && <PacketFrame html={html} anchor={anchor} />}</Dialog>
    </div>
  )
}
