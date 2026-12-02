import { useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { motion, useInView, useMotionValue, useMotionValueEvent, useReducedMotion, useScroll, useTransform, type MotionValue } from 'motion/react'
import { ArrowRight, Lock } from 'iconoir-react'
import { FAMILIES, Mark, Status } from './ui'
import { useSmoothScroll } from './useSmoothScroll'
import type { Family } from './api'

export function Wordmark() {
  return <span className="wordmark"><Mark className="wordmark-mark" />TraceForge</span>
}

export function Home() {
  useSmoothScroll()
  useEffect(() => { document.title = 'TraceForge' }, [])
  return (
    <div className="home">
      <header className="bar">
        <div className="wrap bar-in">
          <Link to="/" aria-label="TraceForge, home"><Wordmark /></Link>
          <nav aria-label="Page">
            <a href="#how">How it works</a>
            <a href="#verdicts">Verdicts</a>
            <a href="#measured">Measured</a>
            <Link className="btn btn-primary" to="/start"><span className="btn-label">Start</span></Link>
          </nav>
        </div>
      </header>
      <main>
        <Hero />
        <Story />
        <Verdicts />
        <Measured />
        <Close />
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

/** One route leaves the raw records, crosses the cut and ends in a question. */
function Hero() {
  const rows = [
    ['0.00', 'joint_1', 'angle', '-0.399'],
    ['0.06', 'joint_1', 'angle', '-0.363'],
    ['0.12', 'joint_1', 'angle', '-0.237'],
    ['0.46', 'arm', 'event', 'scheduled'],
    ['2.00', 'joint_1', 'angle', 'sealed'],
  ]
  return (
    <section className="hero">
      <div className="wrap hero-in">
        <div className="hero-copy">
          <h1>Know what your data can answer.</h1>
          <p className="lede">
            TraceForge reads a dataset it has never seen, identifies the questions its evidence can support, and builds those questions with sealed answers.
            You review and approve key decisions along the way.
          </p>
          <div className="hero-cta">
            <Link className="btn btn-primary btn-big" to="/start"><span className="btn-label">Start with a dataset<ArrowRight aria-hidden="true" /></span></Link>
            <a className="btn btn-plain btn-big" href="#how"><span className="btn-label">See how it works</span></a>
          </div>
        </div>
        <div className="hero-art" aria-hidden="true">
          <svg viewBox="0 0 620 560">
            <g className="art-rows">
              {rows.map((r, i) => (
                <g key={i} transform={`translate(28 ${64 + i * 52})`}>
                  <rect width="330" height="40" rx="9" className={i === 4 ? 'row row-sealed' : 'row'} />
                  <text x="18" y="26" className="t-num">{r[0]}</text>
                  <text x="84" y="26" className="t-word">{r[1]}</text>
                  <text x="172" y="26" className="t-dim">{r[2]}</text>
                  <text x="312" y="26" textAnchor="end" className={i === 4 ? 't-dim' : 't-num'}>{r[3]}</text>
                </g>
              ))}
            </g>
            <path className="route route-wide draw d1" pathLength="1" d="M28 34 H440 V248 H560" />
            <path className="route route-wide draw d2" pathLength="1" d="M440 248 V420 H300 V470" />
            <path className="route route-thin draw d1 thin" pathLength="1" d="M28 34 H440 V248 H560" />
            <path className="route route-thin draw d2 thin" pathLength="1" d="M440 248 V420 H300 V470" />
            <g className="late l1">
              <circle cx="28" cy="34" r="6" className="node" />
              <circle cx="560" cy="248" r="6" className="node" />
              <text x="560" y="280" textAnchor="middle" className="t-label">evidence</text>
            </g>
            <g className="late l2">
              <rect x="60" y="470" width="500" height="76" rx="14" className="ask" />
              <text x="84" y="502" className="ask-t">"Observed up to 0.2 s. What will the angle</text>
              <text x="84" y="526" className="ask-t">of joint_1 be at 2 s?"</text>
            </g>
          </svg>
        </div>
      </div>
    </section>
  )
}

const SCENES = [
  { id: 'read', title: 'An agent proposes how to read it', text: 'It examines your files and creates a plan for reading them. TraceForge then extracts the values directly from your data.', tone: 'paper' },
  { id: 'confirm', title: 'You confirm the reading', text: 'TraceForge shows you how it interpreted your data, along with examples and possible issues. You decide whether to approve and continue.', tone: 'paper' },
  { id: 'check', title: 'Question types your data can answer', text: 'TraceForge checks five categories of questions against your data. For each category, it shows whether the available evidence is sufficient. If not, it explains why.', tone: 'stone' },
  { id: 'seal', title: 'The answers are sealed', text: 'A cut is fixed before any model describes the data. What lies past it stays private, and no question may show another’s answer.', tone: 'plum' },
  { id: 'review', title: 'An expert has the last word', text: 'A reviewer judges a sample with the source beside each answer. Families with too many errors are left out of the package.', tone: 'paper' },
]

function Story() {
  const ref = useRef<HTMLElement>(null)
  const reduce = useReducedMotion()
  const { scrollYProgress } = useScroll({ target: ref, offset: ['start start', 'end end'] })
  const [now, setNow] = useState(0)
  useMotionValueEvent(scrollYProgress, 'change', (v) => setNow(Math.min(SCENES.length - 1, Math.max(0, Math.floor(v * SCENES.length)))))
  if (reduce)
    return (
      <section className="story-still" id="how" aria-label="How TraceForge works">
        <div className="wrap">
          {SCENES.map((s, i) => (
            <article key={s.id}><div><h2>{s.title}</h2><p>{s.text}</p></div><div className={`still-art tone-${s.tone}`}><Scene i={i} p={undefined} /></div></article>
          ))}
        </div>
      </section>
    )
  return (
    <section className="story" id="how" ref={ref} aria-label="How TraceForge works" style={{ height: `${SCENES.length * 100 + 40}vh` }}>
      <div className={`story-pin tone-${SCENES[now].tone}`}>
        <div className="wrap story-in">
          <div className="story-copy">
            {SCENES.map((s, i) => (
              <div key={s.id} className={`chapter ${i === now ? 'is-on' : i < now ? 'is-past' : 'is-next'}`} aria-hidden={i !== now}>
                <h2>{s.title}</h2>
                <p>{s.text}</p>
              </div>
            ))}
            <div className="story-rail" aria-hidden="true">
              <motion.i style={{ scaleX: scrollYProgress }} />
            </div>
          </div>
          <div className="story-stage" aria-hidden="true">
            {SCENES.map((s, i) => <Plate key={s.id} i={i} progress={scrollYProgress} />)}
          </div>
        </div>
      </div>
    </section>
  )
}

const ramp = (v: number, a: number, b: number) => Math.min(1, Math.max(0, (v - a) / (b - a)))

/** Each plate rides up through the stage as its chapter passes. */
function Plate({ i, progress }: { i: number; progress: MotionValue<number> }) {
  const n = SCENES.length
  const a = i / n
  const b = (i + 1) / n
  const pad = 0.035
  const first = i === 0
  const last = i === n - 1
  // 0 to 1 across each edge, written as functions: the ranges reach past the scroll's ends
  const enter = (v: number) => (first ? 1 : ramp(v, a - pad, a + pad))
  const leave = (v: number) => (last ? 0 : ramp(v, b - pad, b + pad))
  const transform = useTransform(progress, (v) => `translateY(${((1 - enter(v)) - leave(v)) * 90}%)`)
  const o = useTransform(progress, (v) => enter(v) * (1 - leave(v)))
  const local = useTransform(progress, (v) => (first ? 0.15 + 0.85 * ramp(v, 0, b - 0.06) : ramp(v, a, b - 0.06)))
  return <motion.div className="plate" style={{ opacity: o, transform }}><Scene i={i} p={local} /></motion.div>
}

function Scene({ i, p }: { i: number; p: MotionValue<number> | undefined }) {
  const full = useMotionValue(1)
  const live = p ?? full
  const len = live
  const on = (at: number) => ({ at, p: live, fixed: !p })
  if (i === 0) return <SceneRead len={len} on={on} />
  if (i === 1) return <SceneConfirm len={len} on={on} />
  if (i === 2) return <SceneCheck on={on} />
  if (i === 3) return <SceneSeal len={len} on={on} />
  return <SceneReview len={len} on={on} />
}

type On = (at: number) => { at: number; p: MotionValue<number>; fixed: boolean }
function Show({ at, p, fixed, children, className }: { at: number; p: MotionValue<number>; fixed: boolean; children: React.ReactNode; className?: string }) {
  const o = useTransform(p, (v) => (fixed ? 1 : ramp(v, at - 0.08, at + 0.06)))
  return <motion.g style={{ opacity: o }} className={className}>{children}</motion.g>
}

function SceneRead({ len, on }: { len: MotionValue<number>; on: On }) {
  const steps = [['overview', 'two tables, 22 records'], ['fields', 'states hold readings over time'], ['time', 'numbers that never decrease'], ['plan', 'reads all 22, no errors']]
  return (
    <svg viewBox="0 0 560 460">
      <rect x="0.5" y="0.5" width="559" height="459" rx="20" className="sheet" />
      <path d="M72 60 V400" className="route route-ghost" />
      <motion.path d="M72 60 V400" className="route route-thin" style={{ pathLength: len }} />
      {steps.map(([tool, note], k) => (
        <Show key={tool} {...on(0.14 + k * 0.23)}>
          <circle cx="72" cy={84 + k * 92} r="7" className="node" />
          <text x="108" y={80 + k * 92} className="t-strong">{tool}</text>
          <text x="108" y={106 + k * 92} className="t-body">{note}</text>
        </Show>
      ))}
    </svg>
  )
}

function SceneConfirm({ len, on }: { len: MotionValue<number>; on: On }) {
  return (
    <svg viewBox="0 0 560 460">
      <rect x="0.5" y="0.5" width="559" height="459" rx="20" className="sheet" />
      <text x="44" y="66" className="t-strong">An episode is</text>
      <text x="516" y="66" textAnchor="end" className="t-body">one record</text>
      <path d="M44 88 H516" className="hair" />
      <text x="44" y="124" className="t-strong">Time</text>
      <text x="516" y="124" textAnchor="end" className="t-body">continuous, seconds</text>
      <path d="M44 146 H516" className="hair" />
      <Show {...on(0.3)}>
        <rect x="44" y="174" width="472" height="92" rx="12" className="flag" />
        <text x="68" y="212" className="t-strong">Some records hold the same trace</text>
        <text x="68" y="240" className="t-body">22 records may be 16 episodes</text>
      </Show>
      <motion.path d="M280 266 V324 H120 V352" className="route route-thin" style={{ pathLength: len }} />
      <motion.path d="M280 266 V324 H440 V352" className="route route-thin" style={{ pathLength: len }} />
      <Show {...on(0.75)}>
        <rect x="44" y="352" width="152" height="60" rx="12" className="chip" />
        <text x="120" y="388" textAnchor="middle" className="t-strong">Correct it</text>
        <rect x="364" y="352" width="152" height="60" rx="12" className="chip chip-fill" />
        <text x="440" y="388" textAnchor="middle" className="t-inv">Approve</text>
      </Show>
    </svg>
  )
}

const CTI: [Family, 'yes' | 'some' | 'no', string][] = [
  ['direct', 'some', '94 of 94'], ['predictive', 'some', '42 of 94'], ['counterfactual', 'no', 'no matched re-run'], ['explanation', 'some', '93 of 94'], ['clarification', 'some', '93 of 94'],
]
function SceneCheck({ on }: { on: On }) {
  return (
    <svg viewBox="0 0 560 460">
      <rect x="0.5" y="0.5" width="559" height="459" rx="20" className="sheet" />
      {CTI.map(([f, tone, note], k) => (
        <Show key={f} {...on(0.12 + k * 0.17)}>
          <circle cx="60" cy={72 + k * 78} r="9" className={`dot dot-${tone}`} />
          {tone === 'no' && <path d={`M54 ${66 + k * 78} l12 12 m0 -12 l-12 12`} className="dot-x" />}
          <text x="92" y={79 + k * 78} className="t-strong">{FAMILIES[f].name}</text>
          <text x="516" y={79 + k * 78} textAnchor="end" className="t-body">{note}</text>
          {k < 4 && <path d={`M44 ${111 + k * 78} H516`} className="hair" />}
        </Show>
      ))}
    </svg>
  )
}

function SceneSeal({ len, on }: { len: MotionValue<number>; on: On }) {
  return (
    <svg viewBox="0 0 560 460" className="on-plum">
      <path d="M24 150 H536" className="axis" />
            <Show {...on(0.25)}>
        <path d="M262 60 V380" className="cut" />
        <text x="262" y="44" textAnchor="middle" className="t-onplum">the cut</text>
      </Show>
      <motion.path d="M50 170 C78 150 88 126 112 128 S150 168 172 158 S206 118 226 112" className="curve" style={{ pathLength: len }} />
      {[[50, 170], [112, 128], [172, 158], [226, 112]].map(([x, y]) => <circle key={x} cx={x} cy={y} r="8" className="pt" />)}
      <Show {...on(0.55)}>
        <rect x="300" y="92" width="226" height="116" rx="14" className="seal" />
        <path d="M403 148 v-9 a10 10 0 0 1 20 0 v9 M397 148 h32 v24 h-32 z" className="lock" />
      </Show>
      <Show {...on(0.8)}>
        <text x="24" y="300" className="t-onplum">1,088 public facts</text>
        <text x="300" y="300" className="t-onplum">7,572 private facts</text>
        <text x="24" y="330" className="t-onplum-dim">may be described</text>
        <text x="300" y="330" className="t-onplum-dim">kept from the model</text>
      </Show>
    </svg>
  )
}

function SceneReview({ len, on }: { len: MotionValue<number>; on: On }) {
  return (
    <svg viewBox="0 0 560 460">
      <rect x="0.5" y="0.5" width="559" height="459" rx="20" className="sheet" />
      <text x="44" y="66" className="t-body">If the intervention at 0.46 s were left out, what</text>
      <text x="44" y="92" className="t-body">would the angle of joint_1 be at 1 s?</text>
      <motion.path d="M52 122 V236 H92" className="route route-thin" style={{ pathLength: len }} />
      <Show {...on(0.35)}>
        <text x="108" y="180" className="t-strong">Reference answer</text>
        <text x="108" y="206" className="t-body">read from the matched re-run</text>
      </Show>
      <Show {...on(0.55)}>
        <text x="108" y="242" className="t-strong">Where it comes from</text>
        <text x="108" y="268" className="t-body">records.jsonl, its own line and field</text>
      </Show>
      <Show {...on(0.8)}>
        <rect x="44" y="330" width="222" height="72" rx="14" className="chip chip-fill" />
        <text x="155" y="373" textAnchor="middle" className="t-inv">Acceptable</text>
        <rect x="294" y="330" width="222" height="72" rx="14" className="chip" />
        <text x="405" y="373" textAnchor="middle" className="t-strong">Material error</text>
      </Show>
    </svg>
  )
}

function Verdicts() {
  const boards: { name: string; what: string; rows: [Family, string, string][] }[] = [
    // Matches the paper's Table 2: the re-runs stop at 1 s while their originals run 2 s, so counterfactual carries a caveat.
    { name: 'Matched motion pairs', what: 'Simulated physics; re-runs stop at 1 s, not 2 s', rows: (['direct', 'predictive', 'counterfactual', 'explanation', 'clarification'] as Family[]).map((f) => [f, f === 'counterfactual' ? 'supported_with_caveats' : 'supported', '8 of 8']) },
    { name: 'Threat reports', what: 'Real reports: order known, no clock, no re-runs', rows: CTI.map(([f, t, n]) => [f, t === 'no' ? 'not_supported' : 'supported_with_caveats', n]) },
  ]
  return (
    <section className="verdicts" id="verdicts">
      <div className="wrap">
        <div className="sec-head">
          <h2>“Not supported” is an answer.</h2>
          <p>The same checks, two datasets. One has matched re-runs, so it can answer what-if questions. The other does not, and TraceForge will not pretend.</p>
        </div>
        <div className="boards">
          {boards.map((b) => (
            <div className="board" key={b.name}>
              <h3>{b.name}</h3>
              <p>{b.what}</p>
              <ul>
                {b.rows.map(([f, s, n]) => (
                  <li key={f}><span><strong>{FAMILIES[f].name}</strong><em>{FAMILIES[f].asks}</em></span><span className="board-n">{n}</span><Status status={s} /></li>
                ))}
              </ul>
            </div>
          ))}
        </div>
      </div>
    </section>
  )
}

function Measured() {
  const ref = useRef<HTMLDivElement>(null)
  const seen = useInView(ref, { once: true, margin: '-20% 0px' })
  const bars = [
    { label: 'As the agent read them', n: 87 },
    { label: 'After scripted corrections at the first review point', n: 154 },
  ]
  return (
    <section className="measured" id="measured">
      <div className="wrap measured-in" ref={ref}>
        <div>
          <h2>Measured on one frozen version.</h2>
          <p>198 readings of six datasets by three models, with reworded prompts and repeats. A reading counts when its verdicts and episodes match the reference.</p>
        </div>
        <div className="bars">
          {bars.map((b, i) => (
            <div className="bar-row" key={b.label}>
              <div className="bar-top"><span>{b.label}</span><strong>{b.n} of 198</strong></div>
              <div className="bar-track"><span className={`bar-fill bar-fill-${i}`} style={{ clipPath: `inset(0 ${seen ? 100 - (b.n / 198) * 100 : 100}% 0 0 round 6px)` }} /></div>
            </div>
          ))}
          <p className="fine">The corrections are made by a script standing in for the person who checks the reading. It keeps an edit only if it moves the reading closer to the reference, which a person would not have, so the second figure is an upper bound.</p>
          <p className="fine"><Link to="/evaluation">All results, and every prompt exactly as it was sent<ArrowRight aria-hidden="true" className="inline-ico" /></Link></p>
        </div>
      </div>
    </section>
  )
}

function Close() {
  return (
    <section className="close">
      <div className="wrap close-in">
        <Mark className="close-mark" reversed />
        <h2>Bring a dataset, or replay one of ours.</h2>
        <p><Lock aria-hidden="true" />You agree to what a model sees before it sees anything. Uploads are deleted after 24 hours.</p>
        <Link className="btn btn-light btn-big" to="/start"><span className="btn-label">Start<ArrowRight aria-hidden="true" /></span></Link>
      </div>
    </section>
  )
}
