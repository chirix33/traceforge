import { useEffect, useId, useRef, useState, type ButtonHTMLAttributes, type ReactNode } from 'react'
import { AnimatePresence, motion, useReducedMotion } from 'motion/react'
import { Check, Copy, InfoCircle, NavArrowDown, QuestionMark, WarningTriangle, Xmark } from 'iconoir-react'
import { ThinkingOrb } from 'thinking-orbs'
import type { Family } from './api'

export const FAMILIES: Record<Family, { name: string; asks: string }> = {
  direct: { name: 'Direct', asks: 'What does the record say?' },
  predictive: { name: 'Predictive', asks: 'What comes after the cut?' },
  counterfactual: { name: 'Counterfactual', asks: 'What if one thing had not happened?' },
  explanation: { name: 'Explanation', asks: 'What differs between two runs?' },
  clarification: { name: 'Clarification', asks: 'What must be asked first?' },
}

export function Mark({ className, reversed }: { className?: string; reversed?: boolean }) {
  if (reversed)
    return (
      <svg className={className} viewBox="0 0 160 160" aria-hidden="true">
        <path d="M22 38H138M74 38V124M74 83H128" fill="none" stroke="#F8F6F5" strokeWidth="13" strokeLinecap="square" />
        <path d="M22 38H74V83H128" fill="none" stroke="#B0A4A4" strokeWidth="3.5" strokeLinecap="round" strokeLinejoin="round" />
        <circle cx="22" cy="38" r="5" fill="#B0A4A4" />
        <circle cx="128" cy="83" r="5" fill="#B0A4A4" />
      </svg>
    )
  return (
    <svg className={className} viewBox="0 0 64 64" aria-hidden="true">
      <rect width="64" height="64" rx="14" fill="#5F264A" />
      <path d="M13 17H49M31 17V49M31 32H48" fill="none" stroke="#B0A4A4" strokeWidth="5" strokeLinecap="square" />
      <circle cx="48" cy="32" r="3.5" fill="#B0A4A4" />
    </svg>
  )
}

type BtnProps = ButtonHTMLAttributes<HTMLButtonElement> & { kind?: 'primary' | 'quiet' | 'plain'; busy?: boolean; icon?: ReactNode }
export function Button({ kind = 'primary', busy, icon, children, disabled, ...rest }: BtnProps) {
  return (
    <button type="button" {...rest} disabled={disabled || busy} aria-busy={busy || undefined} className={`btn btn-${kind} ${rest.className ?? ''}`}>
      {busy ? <span className="btn-dots" aria-hidden="true"><i /><i /><i /></span> : null}
      <span className={busy ? 'btn-hidden' : 'btn-label'}>{children}{icon}</span>
    </button>
  )
}

export function Banner({ tone = 'note', title, lines, onClose, children }: { tone?: 'note' | 'caution' | 'problem' | 'good'; title?: string; lines?: string[]; onClose?: () => void; children?: ReactNode }) {
  const Icon = tone === 'good' ? Check : tone === 'note' ? InfoCircle : WarningTriangle
  return (
    <div className={`banner banner-${tone}`} role={tone === 'problem' ? 'alert' : 'status'}>
      <Icon aria-hidden="true" />
      <div>
        {title && <strong>{title}</strong>}
        {lines?.map((l, i) => <p key={i}>{l}</p>)}
        {children}
      </div>
      {onClose && <button type="button" className="icon-btn" onClick={onClose} aria-label="Dismiss"><Xmark /></button>}
    </div>
  )
}

/** An error that eases in above the step's content. */
export function Problems({ lines, onClose }: { lines: string[]; onClose: () => void }) {
  const reduce = useReducedMotion()
  return (
    <AnimatePresence>
      {lines.length > 0 && (
        <motion.div
          initial={{ opacity: 0, transform: reduce ? 'none' : 'translateY(-6px)' }}
          animate={{ opacity: 1, transform: 'translateY(0px)' }}
          exit={{ opacity: 0, transform: reduce ? 'none' : 'translateY(-6px)' }}
          transition={{ duration: 0.2, ease: [0.23, 1, 0.32, 1] }}
        >
          <Banner tone="problem" title="That did not go through" lines={lines.map((l) => l.charAt(0).toUpperCase() + l.slice(1) + (/[.!?]$/.test(l) ? '' : '.'))} onClose={onClose} />
        </motion.div>
      )}
    </AnimatePresence>
  )
}

/** A short confirmation that leaves by itself; screen readers hear it once. */
export function Notice({ text, onDone, seconds = 5, tone = 'ok' }: { text: string; onDone: () => void; seconds?: number; tone?: 'ok' | 'accent' }) {
  const [shown, setShown] = useState(true)
  const reduce = useReducedMotion()
  useEffect(() => {
    const t = window.setTimeout(() => setShown(false), seconds * 1000)
    return () => window.clearTimeout(t)
  }, [seconds])
  return (
    <AnimatePresence onExitComplete={onDone}>
      {shown && (
        <motion.div className={`notice ${tone === 'accent' ? 'notice-accent' : ''}`} role="status" initial={{ opacity: 0, transform: reduce ? 'none' : 'translateY(-6px)' }}
          animate={{ opacity: 1, transform: 'translateY(0px)' }} exit={{ opacity: 0, transform: reduce ? 'none' : 'translateY(-6px)' }}
          transition={{ duration: 0.2, ease: [0.23, 1, 0.32, 1] }}>
          {tone === 'accent' ? <InfoCircle aria-hidden="true" /> : <Check aria-hidden="true" />}<span>{text}</span>
          <button type="button" className="icon-btn" onClick={() => setShown(false)} aria-label="Dismiss"><Xmark /></button>
        </motion.div>
      )}
    </AnimatePresence>
  )
}

export function Dialog({ open, title, onClose, children, actions, wide, className = '' }: { open: boolean; title: string; onClose: () => void; children: ReactNode; actions?: ReactNode; wide?: boolean; className?: string }) {
  const ref = useRef<HTMLDialogElement>(null)
  const id = useId()
  useEffect(() => {
    const d = ref.current
    if (!d) return
    if (open && !d.open) d.showModal()
    if (!open && d.open) d.close()
  }, [open])
  // the close event arrives late: if the dialog was opened again meanwhile, it must stay open
  return (
    <dialog ref={ref} className={`dialog ${wide ? 'dialog-wide' : ''} ${className}`} aria-labelledby={id} onClose={() => { if (!ref.current?.open) onClose() }} onClick={(e) => e.target === ref.current && onClose()}>
      <div className="dialog-in">
        <header><h2 id={id}>{title}</h2><button type="button" className="icon-btn" onClick={onClose} aria-label="Close"><Xmark /></button></header>
        <div className="dialog-body">{open && children}</div>
        {actions && <footer>{actions}</footer>}
      </div>
    </dialog>
  )
}

export function More({ label, children, open }: { label: ReactNode; children: ReactNode; open?: boolean }) {
  return (
    <details className="more" open={open}>
      <summary><span>{label}</span><NavArrowDown aria-hidden="true" /></summary>
      <div className="more-body">{children}</div>
    </details>
  )
}

export function Tick({ checked, onChange, children, disabled }: { checked: boolean; onChange: (v: boolean) => void; children: ReactNode; disabled?: boolean }) {
  return (
    <label className="tick">
      <input type="checkbox" checked={checked} disabled={disabled} onChange={(e) => onChange(e.target.checked)} />
      <span className="tick-box" aria-hidden="true"><svg viewBox="0 0 16 16"><path d="M3.5 8.5l3 3 6-7" /></svg></span>
      <span className="tick-text">{children}</span>
    </label>
  )
}

export function Status({ status }: { status: string }) {
  const map: Record<string, [string, string]> = {
    supported: ['Supported', 'yes'],
    supported_with_caveats: ['With caveats', 'some'],
    not_supported: ['Not supported', 'no'],
    passed: ['Passed', 'yes'],
    regenerate: ['Rebuild once', 'some'],
    demoted: ['Left out', 'no'],
  }
  const [text, tone] = map[status] ?? [status, 'no']
  return <span className={`status status-${tone}`}><i aria-hidden="true" />{text}</span>
}

export function CopyButton({ text, label = 'Copy' }: { text: string; label?: string }) {
  const [done, setDone] = useState(false)
  return (
    <Button kind="quiet" icon={done ? <Check aria-hidden="true" /> : <Copy aria-hidden="true" />} onClick={async () => {
      try {
        await navigator.clipboard.writeText(text)
        setDone(true)
        setTimeout(() => setDone(false), 1800)
      } catch { /* the text is selectable beside the button */ }
    }}>{done ? 'Copied' : label}</Button>
  )
}

type OrbState = 'working' | 'searching' | 'solving' | 'connecting' | 'weaving' | 'composing' | 'breathing' | 'shaping'

/** A thinking orb in brand ink: its dark dots are screened to plum over the white card. */
export function Orb({ state, size = 64 }: { state: OrbState; size?: 20 | 64 }) {
  return <span className="orb" style={{ width: size, height: size }} aria-hidden="true"><ThinkingOrb state={state} size={size} theme="light" /></span>
}

const PHRASES: Record<string, string[]> = {
  any: ['Tracing', 'Untangling', 'Following the thread', 'Reading between the rows', 'Weighing evidence', 'Pacing the timeline', 'Connecting dots', 'Squinting', 'Retracing', 'Mulling', 'Unspooling', 'Plotting a route'],
  overview: ['Surveying', 'Getting my bearings', 'Taking inventory'],
  structure: ['Mapping the joins', 'Finding the seams', 'Sounding out the shape'],
  fields: ['Walking the fields', 'Inspecting columns', 'Peeking into keys'],
  sample: ['Holding one record to the light', 'Sampling', 'Reading a row slowly'],
  values: ['Counting distinct things', 'Sorting the values', 'Tallying'],
  time: ['Checking the clock', 'Ordering moments', 'Setting the metronome'],
  document: ['Leafing through', 'Reading the fine print'],
  try_plan: ['Forging a plan', 'Test-driving the plan', 'Checking it reads true'],
  finish: ['Closing the loop', 'Summing up', 'Signing the plan'],
  reading: ['Reading every record', 'Laying out the card'],
  link: ['Tying facts to sentences', 'Threading evidence'],
  check: ['Checking the evidence', 'Testing each question family', 'Weighing what the data can say'],
  freeze: ['Drawing the cut', 'Sealing the answers', 'Locking the box'],
  describe: ['Describing only what shows', 'Choosing words', 'Writing with citations'],
  language: ['Stating events plainly', 'Forging sentences'],
  items: ['Forging questions', 'Pairing questions with sealed answers', 'Checking nothing leaks'],
  package: ['Wrapping', 'Stamping the receipts', 'Tying the bow'],
}
const ORBS: Record<string, OrbState> = {
  overview: 'searching', structure: 'connecting', fields: 'searching', sample: 'searching', values: 'searching', time: 'searching', document: 'searching',
  try_plan: 'solving', finish: 'composing', reading: 'working', link: 'connecting', check: 'solving', freeze: 'shaping', describe: 'composing',
  language: 'composing', items: 'weaving', package: 'shaping', any: 'breathing',
}

export function Thinking({ about, elapsed, size = 64 }: { about?: string; elapsed?: number; size?: 20 | 64 }) {
  const key = about && PHRASES[about] ? about : 'any'
  const [phrase, setPhrase] = useState(PHRASES[key][0])
  const reduce = useReducedMotion()
  useEffect(() => {
    const pool = key === 'any' ? PHRASES.any : [...PHRASES[key], ...PHRASES.any.slice(0, 4)]
    const pick = () => setPhrase((p) => {
      const rest = pool.filter((x) => x !== p)
      return rest[Math.floor(Math.random() * rest.length)]
    })
    setPhrase(PHRASES[key][Math.floor(Math.random() * PHRASES[key].length)])
    const id = setInterval(pick, 2800)
    return () => clearInterval(id)
  }, [key])
  return (
    <div className={`thinking thinking-${size}`}>
      <Orb state={ORBS[key]} size={size} />
      <div>
        <span className="sr">Working</span>
        <span className="thinking-words" aria-hidden="true">
          <AnimatePresence mode="popLayout" initial={false}>
            <motion.span key={phrase} initial={{ opacity: 0, filter: reduce ? 'none' : 'blur(3px)' }} animate={{ opacity: 1, filter: 'blur(0px)' }} exit={{ opacity: 0, filter: reduce ? 'none' : 'blur(3px)' }} transition={{ duration: 0.25, ease: [0.23, 1, 0.32, 1] }}>
              {phrase}&hellip;
            </motion.span>
          </AnimatePresence>
        </span>
        {elapsed !== undefined && <small className="thinking-time">{fmtTime(elapsed)}</small>}
      </div>
    </div>
  )
}

export const fmtTime = (s: number) => (s < 60 ? `${Math.round(s)}s` : `${Math.floor(s / 60)}m ${String(Math.round(s % 60)).padStart(2, '0')}s`)
export const fmtSize = (b: number) => (b < 1024 ? `${b} B` : b < 1048576 ? `${(b / 1024).toFixed(0)} KB` : `${(b / 1048576).toFixed(1)} MB`)

/** A title with a "?" that opens a small box under it, on a click or a tap (never on hover).
 *  It closes with Escape, its close button, or a click or tap outside; focus moves into it and back. */
export function InfoTip({ title, label, children }: { title: ReactNode; label: string; children: ReactNode }) {
  const [open, setOpen] = useState(false)
  const box = useRef<HTMLDivElement>(null)
  const button = useRef<HTMLButtonElement>(null)
  const id = useId()
  useEffect(() => {
    if (!open) return
    box.current?.querySelector<HTMLElement>('.tip-close')?.focus()
    const key = (e: KeyboardEvent) => { if (e.key === 'Escape') { e.stopPropagation(); setOpen(false); button.current?.focus() } }
    const away = (e: PointerEvent) => { const t = e.target as Node; if (!box.current?.contains(t) && !button.current?.contains(t)) setOpen(false) }
    document.addEventListener('keydown', key, true)
    document.addEventListener('pointerdown', away)
    return () => { document.removeEventListener('keydown', key, true); document.removeEventListener('pointerdown', away) }
  }, [open])
  return (
    <>
      <div className="info-row">
        <span className="info-title">{title}</span>
        <button ref={button} type="button" className="tip-btn" aria-label={label} aria-expanded={open} aria-controls={open ? id : undefined}
          onClick={() => { if (open) { setOpen(false); button.current?.focus() } else setOpen(true) }}>
          <QuestionMark aria-hidden="true" />
        </button>
      </div>
      {open && (
        <div ref={box} id={id} className="tip" role="dialog" aria-label={label}>
          <div className="tip-top"><div className="tip-text">{children}</div>
            <button type="button" className="icon-btn tip-close" aria-label="Close" onClick={() => { setOpen(false); button.current?.focus() }}><Xmark /></button></div>
        </div>
      )}
    </>
  )
}
