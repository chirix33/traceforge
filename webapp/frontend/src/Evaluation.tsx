import { useEffect, useId, useRef, useState, type KeyboardEvent, type ReactNode } from 'react'
import { Link } from 'react-router-dom'
import { animate, useInView, useReducedMotion } from 'motion/react'
import { NavArrowDown, OpenNewWindow } from 'iconoir-react'
import { CopyButton } from './ui'
import { Wordmark } from './Home'
import prompts from './content/prompts.json'
import './styles/evaluation.css'

/* The results are the paper's (2026-12-02), checked against runs/expert-review-v1/scores/scores.json and
 * runs/stage1-eval-v1 (summary.txt, after_rules.md, table.md). The prompts come from the frozen code
 * through webapp/scripts/build_prompts.py, which refuses to write if a reading prompt's fingerprint is off. */

const READING = { runs: 198, right: 87, afterEdits: 154 }
const WRONG_VERDICT_RUNS = 17
const EXPERT = { accepted: 163, judged: 178 }
const DOMAINS = [ // the paper's order and names
  { name: 'Physics', dataset: 'SimPhysQA matched motion pairs', judged: 40, accepted: 40, majority: 82 },
  { name: 'Cyber', dataset: 'ChronoCTI threat reports', judged: 40, accepted: 33, majority: 67 },
  { name: 'Health', dataset: 'simglucose', judged: 50, accepted: 50, majority: 91 },
  { name: 'Robot', dataset: 'Unitree H2 event log', judged: 48, accepted: 40, majority: 86 },
]
const JUDGES = [
  { model: 'GPT-5.6 Sol', agree: 69.0, judged: 168 },
  { model: 'Gemma 4 31B', agree: 83.3, judged: 114 },
  { model: 'Qwen3.6 27B, reasoning off', agree: 89.3, judged: 140 },
]
const DISAGREEMENTS = { all: 86, modelFlagged: 74 }

const pct = (a: number, b: number) => Math.round((a / b) * 100)

export function Evaluation() {
  useEffect(() => { document.title = 'Our Results · TraceForge' }, [])
  // arriving from another page: start at the top, unless the link names a section
  useEffect(() => { if (!window.location.hash) window.scrollTo(0, 0) }, [])
  return (
    <div className="home ev-page">
      <header className="bar">
        <div className="wrap bar-in">
          <Link to="/" aria-label="TraceForge, home"><Wordmark /></Link>
          <nav aria-label="Page">
            <a href="#results">Results</a>
            <a href="#prompts">Prompts</a>
            <Link className="btn btn-primary" to="/start"><span className="btn-label">Start</span></Link>
          </nav>
        </div>
      </header>
      <main>
        <section className="ev-head">
          <div className="wrap">
            <h1>Our Results with TraceForge 1.0.0</h1>
            <p className="lede">Four domains, three model families and domain experts. Below, the results at a glance, then every prompt TraceForge sent, exactly as it was sent.</p>
          </div>
        </section>
        <Results />
        <ByDomain />
        <Prompts />
      </main>
      <footer className="foot">
        <div className="wrap foot-in">
          <Wordmark />
          <p>MIT license. Datasets keep their own licenses.</p>
          <p className="mono">v1.0.0</p>
        </div>
      </footer>
    </div>
  )
}

/* ------------------------------------------------------------------ the figures */

/** A number that counts up once it is in view; the final value for screen readers and reduced motion. */
function CountUp({ to, on, decimals = 0, suffix = '' }: { to: number; on: boolean; decimals?: number; suffix?: string }) {
  const reduce = useReducedMotion()
  const [v, setV] = useState(reduce ? to : 0)
  useEffect(() => {
    if (reduce) { setV(to); return }
    if (!on) return
    const c = animate(0, to, { duration: 1.1, ease: [0.22, 1, 0.36, 1], onUpdate: setV })
    return () => c.stop()
  }, [on, to, reduce])
  const shown = `${v.toFixed(decimals)}${suffix}`
  const final = `${to.toFixed(decimals)}${suffix}`
  return <><span aria-hidden="true">{shown}</span><span className="sr-only">{final}</span></>
}

function Bar({ share, on, tone = 'plum', delay = 0, label }: { share: number; on: boolean; tone?: 'plum' | 'stone'; delay?: number; label: string }) {
  return (
    <div className="ev-track" role="img" aria-label={label}>
      <span className={`ev-fill is-${tone}`} style={{ clipPath: `inset(0 ${on ? 100 - share * 100 : 100}% 0 0 round 4px)`, transitionDelay: `${delay}ms` }} />
    </div>
  )
}

function Card({ title, children }: { title: string; children: (on: boolean) => ReactNode }) {
  const ref = useRef<HTMLElement>(null)
  const on = useInView(ref, { once: true, margin: '-12% 0px' })
  return <article className="ev-card" ref={ref}><h2>{title}</h2>{children(on)}</article>
}

function Results() {
  return (
    <section className="ev-results" id="results" aria-label="Results">
      <div className="wrap ev-grid">
        <Card title="Reading the data">
          {(on) => (
            <>
              <p className="ev-big"><CountUp to={READING.right} on={on} /><small> of {READING.runs} runs</small></p>
              <p>right as read: every question-type verdict and every episode matches a hand-written reference reader.</p>
              <div className="ev-bars">
                <div><div className="ev-bar-top"><span>As read</span><strong>{READING.right}</strong></div>
                  <Bar share={READING.right / READING.runs} on={on} tone="stone" label={`${READING.right} of ${READING.runs} runs right as read`} /></div>
                <div><div className="ev-bar-top"><span>After a person’s edits at the first review point</span><strong>{READING.afterEdits}</strong></div>
                  <Bar share={READING.afterEdits / READING.runs} on={on} delay={140} label={`${READING.afterEdits} of ${READING.runs} runs right after the edits`} /></div>
              </div>
              <p className="ev-fine">The edits were made by a script standing in for that person, so {READING.afterEdits} is an upper bound.</p>
            </>
          )}
        </Card>
        <Card title="No over-claiming">
          {(on) => (
            <>
              <p className="ev-big"><CountUp to={0} on={on} /><small> question types over-claimed</small></p>
              <p>{WRONG_VERDICT_RUNS} finished runs had a wrong verdict. Every one ruled out or weakened a question type the data supports, and none claimed one the data could not support.</p>
              <div className="ev-dots" role="img" aria-label={`${WRONG_VERDICT_RUNS} wrong verdicts, all on the cautious side`}>
                {Array.from({ length: WRONG_VERDICT_RUNS }, (_, i) => <span key={i} className={on ? 'is-on' : ''} style={{ transitionDelay: `${i * 35}ms` }} />)}
              </div>
              <p className="ev-fine">Each dot is one of the {WRONG_VERDICT_RUNS} runs: all on the cautious side.</p>
            </>
          )}
        </Card>
        <Card title="Expert review">
          {(on) => (
            <>
              <p className="ev-big"><CountUp to={EXPERT.accepted} on={on} /><small> of {EXPERT.judged} questions accepted</small></p>
              <p>{((EXPERT.accepted / EXPERT.judged) * 100).toFixed(1)}%, judged by domain experts against the source records.</p>
              <ul className="ev-thin">
                {DOMAINS.map((d, i) => (
                  <li key={d.name}><span>{d.name}</span><Bar share={d.accepted / d.judged} on={on} delay={i * 90} label={`${d.name}: ${d.accepted} of ${d.judged} accepted`} /><strong>{d.accepted}/{d.judged}</strong></li>
                ))}
              </ul>
            </>
          )}
        </Card>
        <Card title="Model judges against the experts">
          {(on) => (
            <>
              <p className="ev-big"><CountUp to={69} on={on} suffix="%" /><small> to </small><CountUp to={89} on={on} suffix="%" /></p>
              <p>overall agreement with the experts, for the three models judging the same questions with the same rubric, without seeing the experts’ verdicts.</p>
              <ul className="ev-thin">
                {JUDGES.map((j, i) => (
                  <li key={j.model}><span>{j.model}</span><Bar share={j.agree / 100} on={on} delay={i * 90} label={`${j.model}: ${Math.round(j.agree)}% agreement`} /><strong>{Math.round(j.agree)}%</strong></li>
                ))}
              </ul>
              <p className="ev-fine">Of the {DISAGREEMENTS.all} disagreements, {DISAGREEMENTS.modelFlagged} were a model flagging an error the expert did not.</p>
            </>
          )}
        </Card>
      </div>
    </section>
  )
}

function ByDomain() {
  return (
    <section className="ev-domains" aria-labelledby="ev-domains-h">
      <div className="wrap">
        <h2 id="ev-domains-h">By domain</h2>
        <div className="ev-table-wrap">
          <table className="ev-table">
            <thead><tr><th scope="col">Domain</th><th scope="col">Questions judged</th><th scope="col">Accepted by the expert</th><th scope="col">Model majority agrees with the expert</th></tr></thead>
            <tbody>
              {DOMAINS.map((d) => (
                <tr key={d.name}>
                  <th scope="row">{d.name}<small>{d.dataset}</small></th>
                  <td>{d.judged}</td>
                  <td>{d.accepted} <span className="ev-pct">({pct(d.accepted, d.judged)}%)</span></td>
                  <td>{d.majority}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="ev-fine">The majority is the verdict two or more of the three models gave.</p>
      </div>
    </section>
  )
}

/* ------------------------------------------------------------------ the prompts */

type Source = { path: string; url: string }

function Sources({ list }: { list: Source[] }) {
  return (
    <p className="ev-src">Source: {list.map((s, i) => <span key={s.path}>{i > 0 && ', '}<a href={s.url} target="_blank" rel="noopener noreferrer"><code>{s.path}</code><OpenNewWindow aria-hidden="true" /><span className="sr-only"> (opens in a new tab)</span></a></span>)}</p>
  )
}

function Text({ text, label }: { text: string; label: string }) {
  return (
    <div className="ev-text">
      <div className="ev-text-bar"><span>{text.length.toLocaleString()} characters</span><CopyButton text={text} label="Copy" /></div>
      <pre tabIndex={0} aria-label={label}>{text}</pre>
    </div>
  )
}

function Tabs<T extends { id: string; label: string }>({ tabs, name, render }: { tabs: T[]; name: string; render: (t: T) => ReactNode }) {
  const [at, setAt] = useState(0)
  const id = useId()
  const refs = useRef<(HTMLButtonElement | null)[]>([])
  const keys = (e: KeyboardEvent) => {
    const j = e.key === 'ArrowRight' ? at + 1 : e.key === 'ArrowLeft' ? at - 1 : e.key === 'Home' ? 0 : e.key === 'End' ? tabs.length - 1 : null
    if (j === null) return
    e.preventDefault()
    const k = (j + tabs.length) % tabs.length
    setAt(k); refs.current[k]?.focus()
  }
  return (
    <div className="ev-tabs">
      <div role="tablist" aria-label={name} onKeyDown={keys}>
        {tabs.map((t, i) => (
          <button key={t.id} ref={(el) => { refs.current[i] = el }} type="button" role="tab" id={`${id}-${i}`} aria-controls={`${id}-p`}
            aria-selected={at === i} tabIndex={at === i ? 0 : -1} onClick={() => setAt(i)}>{t.label}</button>
        ))}
      </div>
      <div role="tabpanel" id={`${id}-p`} aria-labelledby={`${id}-${at}`}>{render(tabs[at])}</div>
    </div>
  )
}

function Panel({ name, version, use, children }: { name: string; version: string; use: string; children: ReactNode }) {
  return (
    <details className="ev-panel">
      <summary>
        <span className="ev-panel-line"><strong>{name}</strong><code>{version}</code><span className="ev-use">{use}</span></span>
        <NavArrowDown aria-hidden="true" />
      </summary>
      <div className="ev-panel-body">{children}</div>
    </details>
  )
}

const FAMILY_NAME: Record<string, string> = { direct: 'Direct', predictive: 'Predictive', counterfactual: 'Counterfactual', explanation: 'Explanation', clarification: 'Clarification' }

function Prompts() {
  const r = prompts.reading, c = prompts.context, d = prompts.describe, l = prompts.link, j = prompts.judge
  return (
    <section className="ev-prompts" id="prompts" aria-labelledby="ev-prompts-h">
      <div className="wrap">
        <h2 id="ev-prompts-h">The prompts</h2>
        <p className="ev-intro">Each prompt is written out by the frozen TraceForge code itself, not copied by hand. The reading agent’s four prompts are checked against the fingerprint every run’s receipt records.</p>
        <div className="ev-panels">
          <Panel name={r.name} version={r.version} use={r.use}>
            <Tabs tabs={r.tabs} name="Reading agent prompts" render={(t) => (
              <>
                <dl className="ev-meta">
                  <div><dt>Fingerprint</dt><dd><code>{t.fingerprint}</code></dd></div>
                  <div><dt>Runs</dt><dd>{t.runs}</dd></div>
                  <div className="ev-acc"><dt>Right verdicts, structure only</dt><dd>
                    <ul>{t.accuracy.map((a) => <li key={a.model}><span>{a.model}</span><strong>{pct(a.right, a.of)}%</strong><small>{a.right}/{a.of}</small></li>)}</ul>
                  </dd></div>
                </dl>
                <Text text={t.text} label={`Reading agent, ${t.label}: the full system text`} />
              </>
            )} />
            <p className="ev-note">The text above is the full system message: the instructions, the plan language, the agent loop’s rules and every tool’s description. The reworded prompts change only the four prose paragraphs; the plan language and the example stay word for word. Each run’s task was “{r.task}”, followed by TraceForge’s profile of that dataset, and when three or fewer steps were left: “{r.nudge}”</p>
            <Sources list={r.sources} />
          </Panel>

          <Panel name={c.name} version="dataset context" use={c.use}>
            <Text text={c.frame} label="The frame a dataset description is sent in" />
            <Tabs tabs={c.datasets.map((x) => ({ ...x, id: x.bundle, label: x.dataset }))} name="Dataset descriptions" render={(t) => (
              <Text text={t.text} label={`What the owner of ${t.dataset} told the reading agent`} />
            )} />
            <p className="ev-note">{c.withheld}</p>
            <Sources list={c.sources} />
          </Panel>

          <Panel name={d.name} version={d.version} use={d.use}>
            <Text text={d.text} label="Description writer instructions" />
            <p className="ev-note">With the limits the runs used: summaries up to 250 characters, sentences up to 140. If a description fails its check, the reason is added once and the writer tries again.</p>
            <Sources list={d.sources} />
          </Panel>

          <Panel name={l.name} version={l.version} use={l.use}>
            <Tabs tabs={l.tabs} name="Evidence linker prompts" render={(t) => <Text text={t.text} label={`Evidence linker, ${t.label}`} />} />
            <Sources list={l.sources} />
          </Panel>

          <Panel name={j.name} version={j.version} use={j.use}>
            <Text text={j.text ?? ''} label="Model judge: the full system text" />
            <p className="ev-note">The judges ran TraceForge’s worked-example agent with these instructions, unchanged. Each judgment’s task was “{j.task}” The rubric reached the model through its read_rubric tool, which returned the following (only the last note differs by question type):</p>
            <Tabs tabs={j.rubric.map((x) => ({ ...x, id: x.family, label: FAMILY_NAME[x.family] ?? x.family }))} name="The rubric, by question type" render={(t) => (
              <Text text={t.text} label={`The rubric for ${t.label} questions`} />
            )} />
            <p className="ev-note">Rubric {j.rubric_version}.</p>
            <Sources list={j.sources} />
          </Panel>
        </div>
      </div>
    </section>
  )
}
