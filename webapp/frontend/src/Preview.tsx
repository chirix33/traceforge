import { useEffect, useId, useRef, useState, type KeyboardEvent, type ReactNode } from 'react'
import { createPortal } from 'react-dom'
import { ArrowRight, NavArrowRight, QuestionMark, Xmark } from 'iconoir-react'
import { api, problemsOf, type ModelView, type PNode, type Preview, type PreviewTable } from './api'
import { Banner, Button, Dialog, fmtSize, More, Thinking } from './ui'

/** The window's tabs. */
const TABS = [{ id: 'data', label: 'The data' }, { id: 'model', label: 'What the model sees' }] as const
type Tab = (typeof TABS)[number]['id']
export type Tier = 'shapes' | 'samples'
export const TIER_NAMES: Record<Tier, string> = { shapes: 'Structure only', samples: 'Structure and examples' }

const plural = (n: number, one: string, many = `${one}s`) => `${n.toLocaleString()} ${n === 1 ? one : many}`

/** A fact the window shows, fetched once it is wanted. */
function useFetch<T>(path: string | null) {
  const [data, setData] = useState<T | null>(null)
  const [error, setError] = useState<string[]>([])
  const [again, setAgain] = useState(0)
  useEffect(() => {
    if (!path) return
    let live = true
    setData(null); setError([])
    api<T>(path).then((d) => live && setData(d), (e) => live && setError(problemsOf(e)))
    return () => { live = false }
  }, [path, again])
  return { data, error, retry: () => setAgain((n) => n + 1) }
}

function Loading({ data, error, retry, about, children }: { data: unknown; error: string[]; retry: () => void; about: string; children: ReactNode }) {
  if (error.length) return <Banner tone="problem" title="This could not be loaded" lines={error}><Button kind="quiet" onClick={retry}>Try again</Button></Banner>
  if (!data) return <div className="pv-wait"><Thinking size={20} about={about} /></div>
  return <>{children}</>
}

/** A capped look at a dataset's files, for a prepared dataset or an upload. `path` is its
 *  `.../preview` address; the model tab reads `.../model-view` beside it. */
export function PreviewDialog({ path, title, onClose, use, start = 'data', tier: firstTier = 'shapes' }: {
  path: string | null; title: string; onClose: () => void
  use?: { onClick: () => void; busy?: boolean; disabled?: boolean }
  start?: Tab; tier?: Tier
}) {
  const [tab, setTab] = useState<Tab>(start)
  const [tier, setTier] = useState<Tier>(firstTier)
  useEffect(() => { if (path) { setTab(start); setTier(firstTier) } }, [path, start, firstTier])
  const data = useFetch<Preview>(path && tab === 'data' ? path : null)
  const model = useFetch<ModelView>(path && tab === 'model' ? path.replace(/\/preview$/, '/model-view') : null)
  const id = useId()
  const refs = useRef<Record<string, HTMLButtonElement | null>>({})
  const keys = (e: KeyboardEvent) => {
    const i = TABS.findIndex((t) => t.id === tab)
    const j = e.key === 'ArrowRight' ? i + 1 : e.key === 'ArrowLeft' ? i - 1 : e.key === 'Home' ? 0 : e.key === 'End' ? TABS.length - 1 : null
    if (j === null) return
    e.preventDefault()
    const next = TABS[(j + TABS.length) % TABS.length].id
    setTab(next); refs.current[next]?.focus()
  }
  return (
    <Dialog open={path !== null} wide title={`Preview: ${title}`} onClose={onClose} actions={<>
      <Button kind="quiet" onClick={onClose}>Close</Button>
      {use && <Button busy={use.busy} disabled={use.disabled} onClick={use.onClick} icon={<ArrowRight aria-hidden="true" />}>Use this dataset</Button>}
    </>}>
      <div className="pv-wrap">
      <div className="pv-tabs" role="tablist" aria-label="What to show" onKeyDown={keys}>
        {TABS.map((t) => (
          <button key={t.id} ref={(el) => { refs.current[t.id] = el }} type="button" role="tab" id={`${id}-${t.id}`} aria-controls={`${id}-${t.id}-panel`}
            aria-selected={tab === t.id} tabIndex={tab === t.id ? 0 : -1} onClick={() => setTab(t.id)}>{t.label}</button>
        ))}
      </div>
      <div role="tabpanel" id={`${id}-${tab}-panel`} aria-labelledby={`${id}-${tab}`} className="pv-panel">
        {tab === 'data'
          ? <Loading {...data} about="Opening the files">{data.data && <DataTab p={data.data} />}</Loading>
          : <Loading {...model} about="Asking the reading tools">{model.data && <ModelTab v={model.data} tier={tier} setTier={setTier} />}</Loading>}
      </div>
      </div>
    </Dialog>
  )
}

/** A switch between the two consent levels. */
function TierSwitch({ tier, setTier, label }: { tier: Tier; setTier: (t: Tier) => void; label: string }) {
  const name = useId()
  return (
    <fieldset className="seg pv-switch">
      <legend className="sr-only">{label}</legend>
      <div>
        {(['shapes', 'samples'] as Tier[]).map((t) => (
          <label key={t}><input type="radio" name={name} checked={tier === t} onChange={() => setTier(t)} /><span>{TIER_NAMES[t]}</span></label>
        ))}
      </div>
    </fieldset>
  )
}

const pretty = (text: string) => {
  try { return JSON.stringify(JSON.parse(text), null, 1) } catch { return text }
}

function Shown({ text, label, json }: { text: string; label: string; json?: boolean }) {
  return <pre className="pv-out" tabIndex={0} aria-label={label}>{json ? pretty(text) : text}</pre>
}

function ModelTab({ v, tier, setTier }: { v: ModelView; tier: Tier; setTier: (t: Tier) => void }) {
  return (
    <div className="pv">
      <TierSwitch tier={tier} setTier={setTier} label="Which level to show" />
      <p className="quiet">
        These are the answers TraceForge’s reading tools give the model at this level, made here without any model, so nothing is sent.
        The model asks for more of these as it works; every answer follows the same rule.
      </p>
      <p className="quiet">
        {v.has_description
          ? 'This dataset has a description. The model reads it only if you tick “Let it read the dataset’s description” on the model step.'
          : 'This dataset has no description, so there is none for the model to read.'}
      </p>
      <More open label="What it is given at the start">
        <Shown text={v.start[tier]} label="What the model is given at the start" />
      </More>
      {v.tables.map((t) => (
        <More key={t.id} label={<>{t.file} <span className="pv-count">its fields and one record</span></>}>
          <h4 className="pv-h4">When it asks for the fields</h4>
          <Shown text={t.fields[tier]} label={`The fields of ${t.file}`} />
          <h4 className="pv-h4">When it asks for one record</h4>
          <Shown text={t.sample[tier]} label={`One record of ${t.file}`} json />
        </More>
      ))}
      {v.document && (
        <More label={<>A document <span className="pv-count">when it opens {v.document.id}</span></>}>
          <Shown text={v.document[tier]} label={`What the model sees of ${v.document.id}`} />
        </More>
      )}
    </div>
  )
}

/** The "?" beside the consent question: a small box, opened by a click or a tap, not by hovering. */
export function TierHelp({ path, onSeeAll, slot }: { path: string; onSeeAll: () => void; slot: HTMLElement | null }) {
  const [open, setOpen] = useState(false)
  const box = useRef<HTMLDivElement>(null)
  const button = useRef<HTMLButtonElement>(null)
  const id = useId()
  const view = useFetch<ModelView>(open ? path : null)
  const close = (focus = true) => { setOpen(false); if (focus) button.current?.focus() }
  useEffect(() => {
    if (!open) return
    box.current?.querySelector<HTMLElement>('.tip-close')?.focus()
    const key = (e: globalThis.KeyboardEvent) => { if (e.key === 'Escape') { e.stopPropagation(); setOpen(false); button.current?.focus() } }
    const away = (e: PointerEvent) => {
      const t = e.target as Node
      if (!box.current?.contains(t) && !button.current?.contains(t)) setOpen(false)
    }
    document.addEventListener('keydown', key, true)
    document.addEventListener('pointerdown', away)
    return () => { document.removeEventListener('keydown', key, true); document.removeEventListener('pointerdown', away) }
  }, [open])
  const t = view.data?.tables[0]
  return (
    <>
      <button ref={button} type="button" className="tip-btn" aria-label="What do these two levels mean?" aria-expanded={open} aria-controls={open ? id : undefined} onClick={() => (open ? close() : setOpen(true))}>
        <QuestionMark aria-hidden="true" />
      </button>
      {open && slot && createPortal(
        <div ref={box} id={id} className="tip" role="dialog" aria-label="What the two levels mean">
          <div className="tip-top">
            <p>Structure is like a building’s floor plan: the rooms, their sizes and how they connect, but not what is inside them. Examples let the model look into a few rooms.</p>
            <button type="button" className="icon-btn tip-close" aria-label="Close" onClick={() => close()}><Xmark /></button>
          </div>
          <Loading {...view} about="Asking the reading tools">
            {t && (
              <>
                <p className="quiet">The same record of {t.file}, as the model would get it:</p>
                <div className="tip-two">
                  {(['shapes', 'samples'] as Tier[]).map((tier) => (
                    <figure key={tier}>
                      <figcaption>{TIER_NAMES[tier]}</figcaption>
                      <Shown text={t.sample[tier]} label={`One record, ${TIER_NAMES[tier]}`} json />
                    </figure>
                  ))}
                </div>
              </>
            )}
          </Loading>
          <p><button type="button" className="text-btn" onClick={() => { close(false); onSeeAll() }}>See everything the model could see</button></p>
        </div>,
        slot,
      )}
    </>
  )
}

function DataTab({ p }: { p: Preview }) {
  const L = p.limits
  return (
    <div className="pv">
      {p.description && <p className="pv-about">{p.description}</p>}
      <p className="quiet">
        The files as they are stored, shortened: each table shows its first {L.records} records, each long list its first {L.list_items} items, and long text is cut. The first record of each table is shown most fully; large records after it are shown fewer levels deep.
      </p>
      <section aria-label="Files">
        <h3 className="pv-h">Files</h3>
        <ul className="pv-files">
          {p.files.map((f) => (
            <li key={f.path}>
              <code>{f.path}</code>
              <span>{f.kind === 'table' ? `${plural(f.rows ?? 0, 'record')}${f.sheet ? `, sheet ${f.sheet}` : ''}` : plural(f.count ?? 0, 'document')}</span>
              <small>{fmtSize(f.bytes)}</small>
            </li>
          ))}
        </ul>
        {p.license && <p className="quiet">License: {p.license}</p>}
      </section>
      {p.tables.map((t, i) => (
        <More key={t.id} open={i === 0} label={<>{t.file} <span className="pv-count">{t.shown === t.rows ? (t.rows === 1 ? '1 record' : `all ${plural(t.rows, 'record')}`) : `first ${t.shown.toLocaleString()} of ${plural(t.rows, 'record')}`}</span></>}>
          {t.view === 'grid' ? <Grid t={t} /> : <Tree t={t} />}
        </More>
      ))}
      {p.documents && (
        <More label={<>{p.documents.items[0]?.path.split('/').slice(0, -1).join('/') || 'Documents'} <span className="pv-count">{plural(p.documents.count, 'document')}, {fmtSize(p.documents.bytes)}</span></>}>
          {p.documents.first && (
            <figure className="pv-doc">
              <figcaption>The start of <code>{p.documents.first.path}</code>{p.documents.first.cut && <>, {L.excerpt.toLocaleString()} of its {p.documents.first.chars.toLocaleString()} characters</>}</figcaption>
              <pre tabIndex={0} aria-label={`The start of ${p.documents.first.path}`}>{p.documents.first.excerpt}{p.documents.first.cut ? '…' : ''}</pre>
            </figure>
          )}
          <ul className="pv-docs">
            {p.documents.items.map((d) => <li key={d.path}><code>{d.path.split('/').pop()}</code><small>{fmtSize(d.bytes)}</small></li>)}
          </ul>
          {p.documents.count > p.documents.items.length && <p className="quiet">and {plural(p.documents.count - p.documents.items.length, 'more document')}</p>}
        </More>
      )}
    </div>
  )
}

function Grid({ t }: { t: Extract<PreviewTable, { view: 'grid' }> }) {
  return (
    <>
      <div className="pv-grid" tabIndex={0} role="region" aria-label={`The first rows of ${t.file}`}>
        <table>
          <thead><tr><th scope="col">Row</th>{t.columns.map((c) => <th key={c} scope="col">{c}</th>)}</tr></thead>
          <tbody>{t.cells.map((row, i) => <tr key={i}><th scope="row">{i + 1}</th>{row.map((c, j) => <td key={j}>{c}</td>)}</tr>)}</tbody>
        </table>
      </div>
      {t.more_columns > 0 && <p className="quiet">and {plural(t.more_columns, 'more column')}, not shown</p>}
    </>
  )
}

function Tree({ t }: { t: Extract<PreviewTable, { view: 'tree' }> }) {
  return (
    <>
      <ul className="pv-tree" aria-label={`The first records of ${t.file}`}>
        {t.records.map((r, i) => <Node key={i} name={`Record ${i + 1}`} node={r} start={i === 0} top />)}
      </ul>
      {t.shown < t.rows && <p className="quiet">and {plural(t.rows - t.shown, 'more record')}, not shown</p>}
    </>
  )
}

const size = (n: PNode) => ('l' in n ? n.l.length + n.more : 'o' in n ? n.o.length + n.more : 0)

function Leaf({ name, children }: { name: string; children: ReactNode }) {
  return <li className="pv-leaf"><span className="pv-k">{name}</span><span className="pv-v">{children}</span></li>
}

function Node({ name, node, start = false, top = false }: { name: string; node: PNode; start?: boolean; top?: boolean }) {
  const [open, setOpen] = useState(start)
  if ('s' in node) return <Leaf name={name}><q className="pv-s">{node.s}</q>{node.cut && <small> cut, {node.cut.toLocaleString()} characters in all</small>}</Leaf>
  if ('n' in node) return <Leaf name={name}><span className="pv-n">{String(node.n)}</span></Leaf>
  if ('b' in node) return <Leaf name={name}><span className="pv-n">{String(node.b)}</span></Leaf>
  if ('z' in node) return <Leaf name={name}><span className="pv-z">empty</span></Leaf>
  if ('deep' in node) return <Leaf name={name}><span className="pv-sum">{node.deep === 'list' ? plural(node.size, 'item') : plural(node.size, 'field')}, not opened in this preview</span></Leaf>
  const list = 'l' in node
  const n = size(node)
  if (n === 0) return <Leaf name={name}><span className="pv-z">{list ? 'an empty list' : 'no fields'}</span></Leaf>
  const kids: [string, PNode][] = list ? node.l.map((x, i) => [String(i + 1), x]) : node.o
  return (
    <li className={`pv-branch ${top ? 'is-top' : ''}`}>
      <button type="button" aria-expanded={open} onClick={() => setOpen(!open)}>
        <NavArrowRight aria-hidden="true" />
        <span className="pv-k">{name}</span>
        <span className="pv-sum">{list ? `a list of ${plural(n, 'item')}` : plural(n, 'field')}</span>
      </button>
      {open && (
        <ul>
          {kids.map(([k, v]) => <Node key={k} name={list ? `item ${k}` : k} node={v} />)}
          {node.more > 0 && <li className="pv-more">and {plural(node.more, list ? 'more item' : 'more field')}</li>}
        </ul>
      )}
    </li>
  )
}
