import { useEffect, useId, useMemo, useRef, useState, type ReactNode } from 'react'
import { Copy, NavArrowDown, Plus, Trash } from 'iconoir-react'
import { api, problemsOf } from './api'
import { Banner, Button, Dialog } from './ui'

/* The reading plan, edited with forms or as JSON. Both tabs edit one plan object, so switching never
 * loses a change. A value set back to its default is removed, as the server writes the plan, so a
 * plan nobody changed comes back exactly as it went in. Saving goes through the same path as before. */

type J = Record<string, any> // eslint-disable-line @typescript-eslint/no-explicit-any
export type Kind = 'entities' | 'steps' | 'observations' | 'events' | 'relations' | 'outcomes'
export type RuleAt = { kind: Kind | 'episodes'; number: number }
type Fields = { tables: Record<string, { rows: number; fields: { path: string; types: string[]; lists: boolean }[]; more: number }>; documents: number }
type Finding = { severity: string; code: string; count: number; message: string; text: string; counted: boolean }
type Reading = { episodes: number; counts: Record<string, number>; errors: number; warnings: number; findings: Finding[] }
type Checked = { refused: string[] | null; same?: boolean; changed?: number; new?: Reading & { dead: string[]; uncovered: string[]; unread: string[] }; current?: Reading }

const clone = <T,>(v: T): T => JSON.parse(JSON.stringify(v))
const empty = (v: unknown) => v === undefined || v === null || v === '' || (Array.isArray(v) && !v.length) || (typeof v === 'object' && v !== null && !Array.isArray(v) && !Object.keys(v as object).length)
/** A copy of `obj` with `key` set, or removed when the value is its default or empty. */
function put(obj: J, key: string, value: unknown, dflt?: unknown): J {
  const out = { ...obj }
  if (value === dflt || (dflt === undefined && empty(value))) delete out[key]
  else out[key] = value
  return out
}
/** A scalar typed in a box: kept a number or true/false when it was one. */
function scalar(text: string, before: unknown): unknown {
  if (typeof before === 'number' || typeof before === 'boolean' || before === null) {
    try { const v = JSON.parse(text); if (typeof v === 'number' || typeof v === 'boolean' || v === null) return v } catch { /* text */ }
  }
  return text
}
/** Bring an element to the top of the window's scrolling body, without moving the window itself. */
function reveal(el: Element | null, where: 'start' | 'center' = 'start') {
  const body = el?.closest('.dialog-body')
  if (!el || !body) return
  const off = el.getBoundingClientRect().top - body.getBoundingClientRect().top
  body.scrollTop += where === 'start' ? off - 12 : off - body.clientHeight / 2 + (el as HTMLElement).offsetHeight / 2
}
/** A plan's content with keys in one order, so two plans that say the same compare equal. */
function canon(v: unknown): string {
  if (Array.isArray(v)) return `[${v.map(canon).join(',')}]`
  if (v && typeof v === 'object') return `{${Object.keys(v).filter((k) => (v as J)[k] !== undefined).sort().map((k) => `${JSON.stringify(k)}:${canon((v as J)[k])}`).join(',')}}`
  return JSON.stringify(v)
}
const shown = (v: unknown) => (typeof v === 'string' ? v : v === undefined ? '' : JSON.stringify(v))

/* ------------------------------------------------------------------ what each rule holds */

type F = { k: string; label: string; t: 'ref' | 'opt' | 'text' | 'bool' | 'refs' | 'params' | 'meaning'; help?: string }
export const KINDS: Record<Kind, { title: string; one: string; fields: F[]; blank: J; help: string }> = {
  entities: { title: 'Entities', one: 'entity', help: 'Things the facts are about: a patient, a robot arm, a host.', blank: { id: { path: '' }, kind: { path: '' } }, fields: [
    { k: 'id', label: 'Id', t: 'ref' }, { k: 'kind', label: 'Kind', t: 'ref' }, { k: 'name', label: 'Name', t: 'opt' }] },
  steps: { title: 'Time points', one: 'time point', help: 'The moments the data was recorded at.', blank: { id: { path: '' } }, fields: [
    { k: 'id', label: 'Id', t: 'ref' }, { k: 'index', label: 'Position', t: 'opt' }, { k: 't', label: 'Time (a number)', t: 'opt' },
    { k: 'timestamp', label: 'Time (a date-time)', t: 'opt' },
    { k: 'observed', label: 'The source marks these as the part given as input, with later steps kept apart', t: 'bool', help: 'Only then: its last step becomes the cutoff. Ordinary measurements are not marked.' }] },
  observations: { title: 'Readings', one: 'reading', help: 'Measured or stated values of an entity, at a time point or fixed.', blank: { entity: { path: '' }, quantity: { path: '' }, value: { path: '' } }, fields: [
    { k: 'entity', label: 'Entity', t: 'ref' }, { k: 'quantity', label: 'Quantity', t: 'ref' }, { k: 'value', label: 'Value', t: 'ref' },
    { k: 'unit', label: 'Unit', t: 'opt' }, { k: 'frame', label: 'Frame', t: 'opt' }, { k: 'step', label: 'Time point id', t: 'opt', help: 'None for a fixed property.' }] },
  events: { title: 'Events', one: 'event', help: 'Things that happen: a meal, a push, an attack step.', blank: { type: { path: '' } }, fields: [
    { k: 'id', label: 'Id', t: 'opt', help: 'Default: the type for a record rule, the position for a list rule.' },
    { k: 'id_prefix', label: 'Id prefix', t: 'text' }, { k: 'type', label: 'Type', t: 'ref' }, { k: 'label', label: 'Label', t: 'opt' },
    { k: 'role', label: 'Role', t: 'opt', help: 'occurrence, intervention or control; default occurrence.' },
    { k: 'entities', label: 'Entities involved', t: 'refs' }, { k: 'step', label: 'Time point id', t: 'opt' }, { k: 'end_step', label: 'End time point id', t: 'opt' },
    { k: 't_start', label: 'Start time', t: 'opt' }, { k: 't_end', label: 'End time', t: 'opt' },
    { k: 'scheduled', label: 'Declared ahead of time, not necessarily realised', t: 'bool' }, { k: 'parameters', label: 'Parameters', t: 'params' }] },
  relations: { title: 'Relations', one: 'relation', help: 'Order between two events, with the dataset’s own label and what it means.', blank: { source: { path: '' }, target: { path: '' }, label: { path: '' }, meaning: {} }, fields: [
    { k: 'source', label: 'From event id', t: 'ref' }, { k: 'target', label: 'To event id', t: 'ref' }, { k: 'label', label: 'Label', t: 'ref' },
    { k: 'meaning', label: 'What each label means', t: 'meaning', help: 'A label with no meaning is an error.' },
    { k: 'id_prefix', label: 'Id prefix', t: 'text', help: 'The events’ id prefix, added to both ends.' }] },
  outcomes: { title: 'Outcomes', one: 'outcome', help: 'Results named by the data: a final position, a success.', blank: { name: { path: '' }, value: { path: '' } }, fields: [
    { k: 'name', label: 'Name', t: 'ref' }, { k: 'value', label: 'Value', t: 'ref' }, { k: 'step', label: 'Time point id', t: 'opt' }] },
}
const KIND_ORDER = Object.keys(KINDS) as Kind[]
const MEANINGS = ['before', 'overlap', 'concurrent', 'unrelated']
const PARAM: F[] = [{ k: 'name', label: 'Name', t: 'ref' }, { k: 'value', label: 'Value', t: 'ref' }, { k: 'unit', label: 'Unit', t: 'opt' },
  { k: 'frame', label: 'Frame', t: 'opt' }, { k: 'entity', label: 'Entity', t: 'opt' }]

/* ------------------------------------------------------------------ suggestions from the data */

/** Field paths a reference may name inside a rule: relative to its items first, then from the record root. */
function suggestions(fields: Fields | null, plan: J, rule?: J): string[] {
  if (!fields) return []
  const tables = rule?.table ? [rule.table] : [plan.records?.table, ...(plan.records?.join ?? []).map((j: J) => j.table)]
  const paths = tables.flatMap((t: string) => fields.tables[t]?.fields.map((f) => f.path) ?? [])
  const each = rule?.each ? String(rule.each).replace(/\/$/, '') : ''
  const rel = each ? paths.filter((p) => p.startsWith(each + '/')).map((p) => p.slice(each.length + 1)) : paths.map((p) => p.replace(/^\//, ''))
  return [...new Set([...rel, ...(each ? paths : [])])].filter((p) => p && !p.endsWith('*')).slice(0, 300)
}
const listPaths = (fields: Fields | null, plan: J, rule?: J) => {
  if (!fields) return []
  const tables = rule?.table ? [rule.table] : [plan.records?.table, ...(plan.records?.join ?? []).map((j: J) => j.table)]
  return tables.flatMap((t: string) => fields.tables[t]?.fields.filter((f) => f.path.endsWith('/*')).map((f) => f.path) ?? []).slice(0, 200)
}

function Datalist({ id, options }: { id: string; options: string[] }) {
  return <datalist id={id}>{options.map((o) => <option key={o} value={o} />)}</datalist>
}

/* ------------------------------------------------------------------ one reference */

function RefField({ label, help, value, optional, options, onChange }: { label: string; help?: string; value: unknown; optional?: boolean; options: string[]; onChange: (v: unknown) => void }) {
  const id = useId()
  const r: J | null = value === undefined || value === null ? null : typeof value === 'string' ? { path: value } : (value as J)
  const fixed = r !== null && r.const !== undefined && r.path === undefined
  const set = (next: J | null) => {
    if (next === null || (optional && Object.keys(next).length === 1 && next.path === '')) onChange(undefined)
    else onChange(next)
  }
  const map: [string, unknown][] = Object.entries(r?.map ?? {})
  const setMap = (rows: [string, unknown][]) => set(put(r ?? { path: '' }, 'map', rows.length ? Object.fromEntries(rows) : undefined))
  const advanced = Boolean(fixed || r?.pattern || r?.map || r?.default !== undefined)
  return (
    <div className="pe-ref">
      <label htmlFor={id} className="pe-label">{label}{optional && <span className="pe-opt"> (optional)</span>}</label>
      {fixed ? (
        <div className="pe-fixed"><span>Fixed value</span><input id={id} className="input" value={shown(r!.const)} onChange={(e) => set({ ...r, const: scalar(e.target.value, r!.const) })} /></div>
      ) : (
        <input id={id} className="input" list={`${id}-l`} value={r?.path ?? ''} placeholder={optional ? 'not read' : 'a field'} spellCheck={false}
          onChange={(e) => set(r ? { ...r, path: e.target.value } : { path: e.target.value })} />
      )}
      <Datalist id={`${id}-l`} options={options} />
      {help && <small>{help}</small>}
      <details className="pe-adv" open={advanced || undefined}>
        <summary>More options<NavArrowDown aria-hidden="true" /></summary>
        <div className="pe-adv-body">
          <fieldset className="pe-mode">
            <legend className="sr-only">Where the value comes from</legend>
            <label><input type="radio" checked={!fixed} onChange={() => set({ ...(r ?? {}), path: '', const: undefined })} /> Read a field</label>
            <label><input type="radio" checked={fixed} onChange={() => { const { path: _p, ...rest } = r ?? {}; void _p; set({ ...rest, const: '' }) }} /> A fixed value, not from the data</label>
          </fieldset>
          {!fixed && (
            <div className="pe-two">
              <label className="field"><span>Pattern (a regex)</span><input className="input" value={r?.pattern ?? ''} spellCheck={false} onChange={(e) => set(put(r ?? { path: '' }, 'pattern', e.target.value))} /></label>
              <label className="field"><span>Group taken</span><input className="input" type="number" min={0} value={r?.group ?? 1} onChange={(e) => set(put(r ?? { path: '' }, 'group', Number(e.target.value), 1))} /></label>
            </div>
          )}
          <div className="pe-map">
            <span className="pe-label">Value map</span>
            {map.map(([from, to], i) => (
              <div key={i} className="pe-row">
                <input className="input" aria-label={`Map ${i + 1}: from`} value={from} onChange={(e) => setMap(map.map((m, j) => (j === i ? [e.target.value, m[1]] : m)))} />
                <span aria-hidden="true">→</span>
                <input className="input" aria-label={`Map ${i + 1}: to`} value={shown(to)} onChange={(e) => setMap(map.map((m, j) => (j === i ? [m[0], scalar(e.target.value, m[1])] : m)))} />
                <button type="button" className="icon-btn" aria-label={`Remove map ${i + 1}`} onClick={() => setMap(map.filter((_, j) => j !== i))}><Trash /></button>
              </div>
            ))}
            <Button kind="quiet" icon={<Plus aria-hidden="true" />} onClick={() => setMap([...map, ['', '']])}>Add a mapping</Button>
            {(map.length > 0 || r?.default !== undefined) && (
              <label className="field"><span>For values the map does not list</span><input className="input" placeholder="pass them through" value={shown(r?.default)} onChange={(e) => set(put(r ?? { path: '' }, 'default', e.target.value === '' ? undefined : scalar(e.target.value, r?.default)))} /></label>
            )}
          </div>
        </div>
      </details>
    </div>
  )
}

/* ------------------------------------------------------------------ one rule */

function FieldOf({ f, value, options, onChange }: { f: F; value: unknown; options: string[]; onChange: (v: unknown) => void }) {
  if (f.t === 'ref' || f.t === 'opt') return <RefField label={f.label} help={f.help} value={value} optional={f.t === 'opt'} options={options} onChange={onChange} />
  if (f.t === 'text') return <label className="field"><span>{f.label}</span><input className="input" value={(value as string) ?? ''} onChange={(e) => onChange(e.target.value)} />{f.help && <small>{f.help}</small>}</label>
  if (f.t === 'bool') return <label className="pe-check"><input type="checkbox" checked={Boolean(value)} onChange={(e) => onChange(e.target.checked)} /><span>{f.label}{f.help && <small>{f.help}</small>}</span></label>
  if (f.t === 'refs') {
    const list = (value as unknown[]) ?? []
    return (
      <div className="pe-sub">
        <span className="pe-label">{f.label}</span>
        {list.map((v, i) => (
          <div key={i} className="pe-row pe-row-ref">
            <RefField label={`Entity ${i + 1}`} value={v} options={options} onChange={(nv) => onChange(nv === undefined ? list.filter((_, j) => j !== i) : list.map((x, j) => (j === i ? nv : x)))} />
            <button type="button" className="icon-btn" aria-label={`Remove entity ${i + 1}`} onClick={() => onChange(list.filter((_, j) => j !== i))}><Trash /></button>
          </div>
        ))}
        <Button kind="quiet" icon={<Plus aria-hidden="true" />} onClick={() => onChange([...list, { path: '' }])}>Add an entity</Button>
      </div>
    )
  }
  if (f.t === 'meaning') {
    const rows: [string, string][] = Object.entries((value as J) ?? {})
    const set = (next: [string, string][]) => onChange(Object.fromEntries(next))
    return (
      <div className="pe-sub">
        <span className="pe-label">{f.label}</span>
        {f.help && <small>{f.help}</small>}
        {rows.map(([label, m], i) => (
          <div key={i} className="pe-row">
            <input className="input" aria-label={`Label ${i + 1}`} value={label} onChange={(e) => set(rows.map((x, j) => (j === i ? [e.target.value, x[1]] : x)))} />
            <span aria-hidden="true">means</span>
            <select className="input" aria-label={`What label ${i + 1} means`} value={m} onChange={(e) => set(rows.map((x, j) => (j === i ? [x[0], e.target.value] : x)))}>{MEANINGS.map((v) => <option key={v}>{v}</option>)}</select>
            <button type="button" className="icon-btn" aria-label={`Remove label ${i + 1}`} onClick={() => set(rows.filter((_, j) => j !== i))}><Trash /></button>
          </div>
        ))}
        <Button kind="quiet" icon={<Plus aria-hidden="true" />} onClick={() => set([...rows, ['', 'before']])}>Add a label</Button>
      </div>
    )
  }
  // parameters
  const list = (value as J[]) ?? []
  return (
    <div className="pe-sub">
      <span className="pe-label">{f.label}</span>
      {list.map((p, i) => (
        <div key={i} className="pe-param">
          <div className="pe-param-top"><strong>Parameter {i + 1}</strong>
            <button type="button" className="icon-btn" aria-label={`Remove parameter ${i + 1}`} onClick={() => onChange(list.filter((_, j) => j !== i))}><Trash /></button></div>
          <label className="field"><span>Items, from the event (“.” = the event itself)</span><input className="input" value={p.each ?? '.'} onChange={(e) => onChange(list.map((x, j) => (j === i ? put(x, 'each', e.target.value, '.') : x)))} /></label>
          {PARAM.map((pf) => <FieldOf key={pf.k} f={pf} value={p[pf.k]} options={options} onChange={(v) => onChange(list.map((x, j) => (j === i ? put(x, pf.k, v) : x)))} />)}
        </div>
      ))}
      <Button kind="quiet" icon={<Plus aria-hidden="true" />} onClick={() => onChange([...list, { name: { path: '' }, value: { path: '' } }])}>Add a parameter</Button>
    </div>
  )
}

function RuleCard({ kind, n, rule, plan, fields, tables, hot, onChange, onCopy, onDelete }: {
  kind: Kind; n: number; rule: J; plan: J; fields: Fields | null; tables: string[]; hot: boolean
  onChange: (r: J) => void; onCopy: () => void; onDelete: () => void
}) {
  const options = useMemo(() => suggestions(fields, plan, rule), [fields, plan, rule])
  const iters = useMemo(() => listPaths(fields, plan, rule), [fields, plan, rule])
  const id = useId()
  const spec = KINDS[kind]
  return (
    <section className={`pe-rule ${hot ? 'is-hot' : ''}`} id={`pe-${kind}-${n}`} aria-label={`${spec.title} rule ${n}`} tabIndex={-1}>
      <header>
        <h4>{spec.title} rule {n}</h4>
        <button type="button" className="icon-btn" aria-label={`Duplicate ${spec.title} rule ${n}`} title="Duplicate" onClick={onCopy}><Copy /></button>
        <button type="button" className="icon-btn" aria-label={`Delete ${spec.title} rule ${n}`} title="Delete" onClick={onDelete}><Trash /></button>
      </header>
      <label className="field"><span>Items it reads, from the record root</span>
        <input className="input" list={`${id}-it`} value={rule.each ?? ''} placeholder="the record itself" spellCheck={false} onChange={(e) => onChange(put(rule, 'each', e.target.value, ''))} />
        <small>Empty: each record. “/a/*” : every item of list a.</small></label>
      <Datalist id={`${id}-it`} options={iters} />
      <details className="pe-adv" open={rule.table ? true : undefined}>
        <summary>Read another table<NavArrowDown aria-hidden="true" /></summary>
        <div className="pe-two pe-adv-body">
          <label className="field"><span>Table</span>
            <select className="input" value={rule.table ?? ''} onChange={(e) => onChange(put(put(rule, 'table', e.target.value || undefined), 'on', e.target.value ? rule.on ?? '' : undefined))}>
              <option value="">No, the record’s own</option>{tables.map((t) => <option key={t}>{t}</option>)}</select></label>
          {rule.table !== undefined && <label className="field"><span>Key column both tables share</span><input className="input" value={rule.on ?? ''} onChange={(e) => onChange({ ...rule, on: e.target.value })} /></label>}
        </div>
      </details>
      <div className="pe-fields">
        {spec.fields.map((f) => <FieldOf key={f.k} f={f} value={rule[f.k]} options={options} onChange={(v) => onChange(f.t === 'meaning' ? { ...rule, meaning: v } : put(rule, f.k, v, f.t === 'bool' ? false : undefined))} />)}
      </div>
    </section>
  )
}

/* ------------------------------------------------------------------ sections */

function Section({ id, title, count, open, onToggle, children, help }: { id: string; title: string; count?: string; open: boolean; onToggle: () => void; children: ReactNode; help?: string }) {
  return (
    <section className="pe-sec" id={`pe-sec-${id}`}>
      <h3><button type="button" aria-expanded={open} onClick={onToggle}><span>{title}{count && <span className="pe-n"> {count}</span>}</span><NavArrowDown aria-hidden="true" /></button></h3>
      {open && <div className="pe-sec-body">{help && <p className="quiet">{help}</p>}{children}</div>}
    </section>
  )
}

function PlanForm({ plan, set, fields, at }: { plan: J; set: (p: J) => void; fields: Fields | null; at: RuleAt | null }) {
  const [open, setOpen] = useState<Set<string>>(() => new Set(at ? [at.kind] : ['records', 'episodes']))
  const [hot, setHot] = useState<string | null>(at && at.kind !== 'episodes' ? `${at.kind}-${at.number}` : null)
  const [reading, setReading] = useState<string | null>(null)
  const toggle = (k: string) => setOpen((s) => { const t = new Set(s); if (t.has(k)) t.delete(k); else t.add(k); return t })
  useEffect(() => {
    if (!at) return
    // after the window has opened (opening it moves focus to its first control)
    const timer = setTimeout(() => {
      const el = document.getElementById(at.kind === 'episodes' ? 'pe-sec-episodes' : `pe-${at.kind}-${at.number}`)
      reveal(el); if (el && at.kind !== 'episodes') el.focus({ preventScroll: true })
    }, 120)
    return () => clearTimeout(timer)
  }, [at])
  const tables = fields ? Object.keys(fields.tables) : [plan.records?.table].filter(Boolean)
  const recordFields = fields?.tables[plan.records?.table]?.fields.map((f) => f.path) ?? []
  const top = useMemo(() => suggestions(fields, plan), [fields, plan])
  const E = plan.episodes ?? {}
  const setE = (k: string, v: unknown, d?: unknown) => set({ ...plan, episodes: put(E, k, v, d) })
  const joins: J[] = plan.records?.join ?? []
  const ctx: [string, unknown][] = Object.entries(E.context ?? {})
  const ignored: [string, string][] = Object.entries(plan.ignored ?? {})
  const setIgnored = (rows: [string, string][]) => set(put(plan, 'ignored', rows.length ? Object.fromEntries(rows) : undefined))
  const variants: J | undefined = plan.variants ?? undefined
  const varFields = variants ? fields?.tables[variants.table]?.fields.map((f) => f.path.replace(/^\//, '')) ?? [] : []
  const rules = (k: Kind): J[] => plan[k] ?? []
  const setRules = (k: Kind, list: J[]) => set(put(plan, k, list.length ? list : undefined))
  const listId = useId()

  const readInstead = (path: string, target: string) => {
    const name = path.split(/[/:]/).filter((x) => x && x !== '*').pop() ?? path
    // a skipped field is named from the record root; inside a rule that reads list items, only a path
    // starting with "/" means the record root, so write it that way for every rule
    const root = '/' + path.replace(/^\//, '')
    const rest = ignored.filter(([p]) => p !== path)
    const base = put(plan, 'ignored', rest.length ? Object.fromEntries(rest) : undefined)
    setReading(null)
    if (target.startsWith('events:')) {
      const i = Number(target.split(':')[1])
      set({ ...base, events: rules('events').map((r, j) => (j === i ? { ...r, parameters: [...(r.parameters ?? []), { name: { const: name }, value: { path: root } }] } : r)) })
      setOpen((s) => new Set(s).add('events')); setHot(`events-${i + 1}`)
      setTimeout(() => reveal(document.getElementById(`pe-events-${i + 1}`), 'center'), 50)
    } else if (target === 'outcome') {
      const outs = [...rules('outcomes'), { name: { const: name }, value: { path: root } }]
      set({ ...base, outcomes: outs })
      setOpen((s) => new Set(s).add('outcomes')); setHot(`outcomes-${outs.length}`)
      setTimeout(() => reveal(document.getElementById(`pe-outcomes-${outs.length}`), 'center'), 50)
    } else set(base)
  }

  return (
    <div className="pe-form">
      <Datalist id={listId} options={top} />
      <Section id="records" title="Records" open={open.has('records')} onToggle={() => toggle('records')} help="Which table holds one record, and tables merged into it by a key.">
        <div className="pe-two">
          <label className="field"><span>Table</span><select className="input" value={plan.records?.table ?? ''} onChange={(e) => set({ ...plan, records: { ...plan.records, table: e.target.value } })}>{tables.map((t) => <option key={t}>{t}</option>)}</select></label>
          <label className="field"><span>Id field</span><input className="input" list={`${listId}-rec`} placeholder="the row number" value={plan.records?.id ?? ''} onChange={(e) => set({ ...plan, records: put(plan.records, 'id', e.target.value, '') })} /></label>
          <Datalist id={`${listId}-rec`} options={recordFields} />
        </div>
        <div className="pe-sub">
          <span className="pe-label">Tables joined to it (one row per record)</span>
          {joins.map((j, i) => (
            <div key={i} className="pe-row">
              <select className="input" aria-label={`Join ${i + 1}: table`} value={j.table} onChange={(e) => set({ ...plan, records: { ...plan.records, join: joins.map((x, k) => (k === i ? { ...x, table: e.target.value } : x)) } })}>{tables.map((t) => <option key={t}>{t}</option>)}</select>
              <input className="input" aria-label={`Join ${i + 1}: key column`} placeholder="key column" value={j.on} onChange={(e) => set({ ...plan, records: { ...plan.records, join: joins.map((x, k) => (k === i ? { ...x, on: e.target.value } : x)) } })} />
              <button type="button" className="icon-btn" aria-label={`Remove join ${i + 1}`} onClick={() => set({ ...plan, records: put(plan.records, 'join', joins.filter((_, k) => k !== i)) })}><Trash /></button>
            </div>
          ))}
          <Button kind="quiet" icon={<Plus aria-hidden="true" />} onClick={() => set({ ...plan, records: { ...plan.records, join: [...joins, { table: tables.find((t) => t !== plan.records?.table) ?? tables[0], on: '' }] } })}>Join a table</Button>
        </div>
      </Section>

      <Section id="episodes" title="Episodes" open={open.has('episodes')} onToggle={() => toggle('episodes')} help="Records sharing a key form one episode.">
        <RefField label="Key: records with the same value form one episode" optional value={E.key} options={top} onChange={(v) => setE('key', v)} help="Leave empty for one record per episode." />
        <div className="pe-two">
          <label className="field"><span>Time model</span><select className="input" value={E.time_model} onChange={(e) => setE('time_model', e.target.value)}><option value="continuous">continuous (a number line)</option><option value="timestamped">timestamped (dates and times)</option><option value="ordinal">ordinal (order only)</option></select></label>
          <label className="field"><span>Time unit</span><input className="input" placeholder="none" value={E.time_unit ?? ''} onChange={(e) => setE('time_unit', e.target.value)} /><small>Not in the data: the plan asserts it.</small></label>
        </div>
        <RefField label="Split" optional value={E.split} options={top} onChange={(v) => setE('split', v)} />
        <RefField label="Document the episode belongs to" optional value={E.document} options={top} onChange={(v) => setE('document', v)} />
        <label className="field"><span>Values are</span>
          <select className="input" value={plan.cite ?? ''} onChange={(e) => set(put(plan, 'cite', e.target.value || undefined))}>
            <option value="">TraceForge’s rule decides (documents linked: labels; otherwise the material)</option>
            <option value="evidence">the material itself (checkable evidence)</option><option value="origin">labels written about the documents</option></select>
          <small>Only a person may override the rule, and Gate 1 lists it.</small></label>
        <div className="pe-sub">
          <span className="pe-label">Public context shown with every episode</span>
          {ctx.map(([name, ref], i) => (
            <div key={i} className="pe-param">
              <div className="pe-param-top"><input className="input" aria-label={`Context ${i + 1}: name`} placeholder="name" value={name} onChange={(e) => setE('context', Object.fromEntries(ctx.map((c, k) => (k === i ? [e.target.value, c[1]] : c))))} />
                <button type="button" className="icon-btn" aria-label={`Remove context ${i + 1}`} onClick={() => setE('context', Object.fromEntries(ctx.filter((_, k) => k !== i)))}><Trash /></button></div>
              <RefField label="Read from" value={ref} options={top} onChange={(v) => setE('context', Object.fromEntries(ctx.map((c, k) => (k === i ? [c[0], v ?? { path: '' }] : c))))} />
            </div>
          ))}
          <Button kind="quiet" icon={<Plus aria-hidden="true" />} onClick={() => setE('context', Object.fromEntries([...ctx, [`context_${ctx.length + 1}`, { path: '' }]]))}>Add context</Button>
        </div>
      </Section>

      {KIND_ORDER.map((k) => (
        <Section key={k} id={k} title={KINDS[k].title} count={`(${rules(k).length} ${rules(k).length === 1 ? 'rule' : 'rules'})`} open={open.has(k)} onToggle={() => toggle(k)} help={KINDS[k].help}>
          {rules(k).map((r, i) => (
            <RuleCard key={i} kind={k} n={i + 1} rule={r} plan={plan} fields={fields} tables={tables} hot={hot === `${k}-${i + 1}`}
              onChange={(nr) => setRules(k, rules(k).map((x, j) => (j === i ? nr : x)))}
              onCopy={() => setRules(k, [...rules(k).slice(0, i + 1), clone(r), ...rules(k).slice(i + 1)])}
              onDelete={() => setRules(k, rules(k).filter((_, j) => j !== i))} />
          ))}
          <Button kind="quiet" icon={<Plus aria-hidden="true" />} onClick={() => { setRules(k, [...rules(k), clone(KINDS[k].blank)]); setHot(`${k}-${rules(k).length + 1}`) }}>Add a rule for {KINDS[k].title.toLowerCase()}</Button>
        </Section>
      ))}

      <Section id="variants" title="Re-runs" open={open.has('variants')} onToggle={() => toggle('variants')} help="A table saying that one record is a re-run of another with one event left out.">
        <label className="pe-check"><input type="checkbox" checked={Boolean(variants)} onChange={(e) => set(put(plan, 'variants', e.target.checked ? { table: tables.find((t) => t !== plan.records?.table) ?? tables[0], alternative: '', of: '', omitted: '' } : undefined))} /><span>This dataset declares re-runs</span></label>
        {variants && (
          <div className="pe-two">
            <label className="field"><span>Table</span><select className="input" value={variants.table} onChange={(e) => set({ ...plan, variants: { ...variants, table: e.target.value } })}>{tables.map((t) => <option key={t}>{t}</option>)}</select></label>
            {([['alternative', 'Column: the re-run’s id'], ['of', 'Column: the original’s id'], ['omitted', 'Column: the left-out event’s id']] as const).map(([k, l]) => (
              <label key={k} className="field"><span>{l}</span><input className="input" list={`${listId}-var`} value={variants[k] ?? ''} onChange={(e) => set({ ...plan, variants: { ...variants, [k]: e.target.value } })} /></label>
            ))}
            <label className="field"><span>Prefix added to the left-out id</span><input className="input" value={variants.omitted_prefix ?? ''} onChange={(e) => set({ ...plan, variants: put(variants, 'omitted_prefix', e.target.value, '') })} /></label>
            <Datalist id={`${listId}-var`} options={varFields} />
          </div>
        )}
      </Section>

      <Section id="ignored" title="Not read" count={`(${ignored.length})`} open={open.has('ignored')} onToggle={() => toggle('ignored')} help="Fields left out on purpose, each with a reason.">
        {ignored.map(([path, reason], i) => (
          <div key={i} className="pe-param">
            <div className="pe-row">
              <input className="input" aria-label={`Not read ${i + 1}: field`} list={`${listId}-ig`} value={path} spellCheck={false} onChange={(e) => setIgnored(ignored.map((x, k) => (k === i ? [e.target.value, x[1]] : x)))} />
              <button type="button" className="icon-btn" aria-label={`Remove ${path || `field ${i + 1}`} from this list`} onClick={() => setIgnored(ignored.filter((_, k) => k !== i))}><Trash /></button>
            </div>
            <input className="input" aria-label={`Why ${path || `field ${i + 1}`} is not read`} placeholder="why it is not read" value={reason} onChange={(e) => setIgnored(ignored.map((x, k) => (k === i ? [x[0], e.target.value] : x)))} />
            {reading === path ? (
              <ReadInstead path={path} events={rules('events').length} onDo={(t) => readInstead(path, t)} onCancel={() => setReading(null)} />
            ) : (
              <button type="button" className="text-btn" onClick={() => setReading(path)}>Read this field instead</button>
            )}
          </div>
        ))}
        <Datalist id={`${listId}-ig`} options={recordFields} />
        <Button kind="quiet" icon={<Plus aria-hidden="true" />} onClick={() => setIgnored([...ignored, ['', '']])}>Leave out another field</Button>
      </Section>
    </div>
  )
}

function ReadInstead({ path, events, onDo, onCancel }: { path: string; events: number; onDo: (target: string) => void; onCancel: () => void }) {
  const ownTable = path.includes(':')
  const [target, setTarget] = useState(ownTable ? 'remove' : events ? 'events:0' : 'outcome')
  const id = useId()
  return (
    <div className="pe-instead" role="group" aria-label={`Read ${path}`}>
      <label htmlFor={id}>Read <code>{path}</code> as</label>
      <select id={id} className="input" value={target} onChange={(e) => setTarget(e.target.value)}>
        {!ownTable && Array.from({ length: events }, (_, i) => <option key={i} value={`events:${i}`}>a parameter of events rule {i + 1}</option>)}
        {!ownTable && <option value="outcome">an outcome (a new rule)</option>}
        <option value="remove">nothing yet: only take it off this list</option>
      </select>
      <div className="pe-row"><Button kind="quiet" onClick={onCancel}>Cancel</Button><Button onClick={() => onDo(target)}>Do it</Button></div>
    </div>
  )
}

/* ------------------------------------------------------------------ the check */

const ROWS: [string, string][] = [['episodes', 'Episodes'], ['entities', 'Entities'], ['steps', 'Time points'], ['observations', 'Readings'], ['events', 'Events'],
  ['relations', 'Relations'], ['outcomes', 'Outcomes'], ['variants', 'Re-runs']]

function CheckView({ c, stale }: { c: Checked; stale: boolean }) {
  if (c.refused) return <Banner tone="problem" title="This plan cannot be read" lines={c.refused} />
  const now = c.current!, next = c.new!
  return (
    <div className="pe-result">
      {stale && <Banner tone="caution" lines={['You changed the plan after this check. Check again to see the effect.']} />}
      <p>{c.same ? 'This is the plan in effect now: nothing changes.' : `${c.changed} plan ${c.changed === 1 ? 'element differs' : 'elements differ'} from the plan in effect. Nothing is saved until you read with it.`}</p>
      <table className="pe-table">
        <thead><tr><th scope="col">What is read</th><th scope="col">Now</th><th scope="col">With this plan</th></tr></thead>
        <tbody>
          {ROWS.map(([k, label]) => {
            const a = now.counts[k] ?? 0, b = next.counts[k] ?? 0
            return <tr key={k} className={a !== b ? 'is-diff' : ''}><th scope="row">{label}</th><td>{a.toLocaleString()}</td><td>{b.toLocaleString()}</td></tr>
          })}
          <tr className={now.errors !== next.errors ? 'is-diff' : ''}><th scope="row">Errors</th><td>{now.errors}</td><td>{next.errors}</td></tr>
          <tr className={now.warnings !== next.warnings ? 'is-diff' : ''}><th scope="row">Warnings</th><td>{now.warnings}</td><td>{next.warnings}</td></tr>
        </tbody>
      </table>
      {next.errors > 0 && <Banner tone="problem" title="Errors with this plan" lines={next.findings.filter((f) => f.severity === 'error').map((f) => `${f.count.toLocaleString()} × ${f.text}`)} />}
      {next.findings.some((f) => f.severity === 'warning') && <Banner tone="caution" title="Warnings" lines={next.findings.filter((f) => f.severity === 'warning').map((f) => `${f.count.toLocaleString()} × ${f.text}`)} />}
      <Notes findings={next.findings.filter((f) => f.severity !== 'error' && f.severity !== 'warning')} />
      {next.uncovered.length > 0 && <Banner tone="caution" title="Lists neither read nor left out" lines={next.uncovered} />}
      {next.dead.length > 0 && <Banner tone="caution" title="Rules that select nothing" lines={next.dead} />}
      {next.unread.length > 0 && <p className="quiet">Not read and not listed as left out: {next.unread.join(', ')}.</p>}
    </div>
  )
}

/** What the reader noted but is no problem: folded, without a warning sign. */
export function Notes({ findings }: { findings: { text: string; count: number; counted: boolean }[] }) {
  if (!findings.length) return null
  return (
    <details className="pe-notes">
      <summary>Notes from the reader ({findings.length})<NavArrowDown aria-hidden="true" /></summary>
      <ul>{findings.map((f, i) => <li key={i}>{f.counted || f.count <= 1 ? f.text : `${f.count.toLocaleString()} × ${f.text}`}</li>)}</ul>
    </details>
  )
}

/* ------------------------------------------------------------------ the window */

export function PlanEditor({ open, projectId, plan: start, at, canSave, onSave, onUnchanged, onClose }: {
  open: boolean; projectId: string; plan: J; at: RuleAt | null; canSave: boolean
  /** Saves; returns the problems when the plan was not saved, so they show here with the edits kept. */
  onSave: (plan: J, note: string) => Promise<string[] | null>; onUnchanged: () => void; onClose: () => void
}) {
  const [plan, setPlan] = useState<J>(() => clone(start))
  const [tab, setTab] = useState<'form' | 'json'>('form')
  const [text, setText] = useState('')
  const [jsonError, setJsonError] = useState<string | null>(null)
  const [fields, setFields] = useState<Fields | null>(null)
  const [checked, setChecked] = useState<{ c: Checked; plan: string } | null>(null)
  const [checking, setChecking] = useState(false)
  const [problem, setProblem] = useState<string[]>([])
  const [note, setNote] = useState('')
  const [saving, setSaving] = useState(false)
  const [refused, setRefused] = useState<string[]>([])
  const top = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (!open) return
    setPlan(clone(start)); setTab('form'); setJsonError(null); setChecked(null); setProblem([]); setRefused([]); setNote('')
    api<Fields>(`/projects/${projectId}/plan/fields`).then(setFields, () => setFields(null))
  }, [open]) // eslint-disable-line react-hooks/exhaustive-deps

  /** The plan as it stands, from whichever tab is showing; null if the JSON does not parse. */
  const current = (): J | null => {
    if (tab === 'form') return plan
    try { const p = JSON.parse(text); setJsonError(null); return p } catch (e) { setJsonError(`The JSON does not parse: ${(e as Error).message}. Fix it, or switch back once it does.`); return null }
  }
  const toJson = () => { setText(JSON.stringify(plan, null, 2)); setTab('json') }
  const toForm = () => { const p = current(); if (p) { setPlan(p); setTab('form') } }
  const check = async () => {
    const p = current(); if (!p) return
    setChecking(true); setProblem([])
    try { setChecked({ c: await api<Checked>(`/projects/${projectId}/plan/check`, { plan: p }), plan: JSON.stringify(p) }) } catch (e) { setProblem(problemsOf(e)) }
    setChecking(false)
    const body = top.current?.closest('.dialog-body'); if (body) body.scrollTop = 0
  }
  const save = async () => {
    const p = current(); if (!p) return
    if (canon(p) === canon(start)) { onUnchanged(); return }  // nothing to send
    setSaving(true); setRefused([])
    const lines = await onSave(p, note)
    setSaving(false)
    if (lines) { setRefused(lines); const body = top.current?.closest('.dialog-body'); if (body) body.scrollTop = 0 }
  }
  const live = tab === 'form' ? JSON.stringify(plan) : text
  const stale = checked !== null && checked.plan !== (tab === 'form' ? live : (() => { try { return JSON.stringify(JSON.parse(text)) } catch { return text } })())
  return (
    <Dialog open={open} wide className="dialog-plan" title="Edit the reading plan" onClose={onClose} actions={<>
      <Button kind="quiet" onClick={onClose}>Cancel</Button>
      <Button kind="quiet" busy={checking} onClick={check}>Check</Button>
      <Button busy={saving} disabled={!canSave} onClick={save}>Read with this plan</Button>
    </>}>
      <div ref={top} className="pe-top">
        <p>The plan says where each kind of fact is. Check reads the data with your changes and records nothing; “Read with this plan” saves a new version. No model is called.</p>
        <div className="pv-tabs" role="tablist" aria-label="How to edit">
          <button type="button" role="tab" aria-selected={tab === 'form'} aria-controls="pe-panel" onClick={() => tab !== 'form' && toForm()}>Form</button>
          <button type="button" role="tab" aria-selected={tab === 'json'} aria-controls="pe-panel" onClick={() => tab !== 'json' && toJson()}>Edit as JSON</button>
        </div>
        {jsonError && <Banner tone="problem" lines={[jsonError]} />}
        {refused.length > 0 && <Banner tone="problem" title="The plan was not saved" lines={refused} />}
        {problem.length > 0 && <Banner tone="problem" title="The check did not run" lines={problem} />}
        <div role="status" aria-live="polite">{checked && <CheckView c={checked.c} stale={stale} />}</div>
      </div>
      <div id="pe-panel" role="tabpanel">
        {tab === 'form'
          ? <PlanForm plan={plan} set={setPlan} fields={fields} at={at} />
          : <textarea className="input code-area" spellCheck={false} aria-label="Reading plan as JSON" value={text} onChange={(e) => setText(e.target.value)} />}
      </div>
      <label className="field"><span>Why (optional)</span><input className="input" value={note} maxLength={500} onChange={(e) => setNote(e.target.value)} /></label>
    </Dialog>
  )
}
