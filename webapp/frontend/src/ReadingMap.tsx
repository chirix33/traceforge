import { useCallback, useEffect, useId, useLayoutEffect, useMemo, useRef, useState, type KeyboardEvent, type PointerEvent as RPointerEvent } from 'react'
import { flushSync } from 'react-dom'
import { createRoot } from 'react-dom/client'
import { Download, Frame, Search, Xmark, ZoomIn, ZoomOut } from 'iconoir-react'
import { api, problemsOf } from './api'
import { BOX_H, BOX_W, KIND_WORDS, countWord, find, layout, opens, outline, parentOf, replace, type MapNode, type Placed, type Row } from './mapTree'
import { Banner, Button, Dialog, Thinking } from './ui'
import type { RuleAt } from './PlanEditor'

type View = 'map' | 'list'
const phone = () => typeof window !== 'undefined' && window.matchMedia('(max-width: 48rem)').matches
const cut = (s: string, n: number) => (s.length <= n ? s : s.slice(0, n - 1) + '…')

/** The reading as a tree you open node by node. Read-only: nothing here changes the plan. */
/** `openEpisode`: open the map at that episode (listed, loaded and selected). */
export function ReadingMap({ projectId, name, open, onClose, onEditRule, openEpisode }: { projectId: string; name: string; open: boolean; onClose: () => void; onEditRule?: (at: RuleAt) => void; openEpisode?: string | null }) {
  const [tree, setTree] = useState<MapNode | null>(null)
  const [error, setError] = useState<string[]>([])
  const [again, setAgain] = useState(0)
  const [shown, setShown] = useState<Set<string>>(new Set(['dataset']))
  const [sel, setSel] = useState<string | null>(null)
  const [view, setView] = useState<View>(phone() ? 'list' : 'map')
  const [sheet, setSheet] = useState(false)
  const [loading, setLoading] = useState<string | null>(null)
  const [loadError, setLoadError] = useState<string[]>([])
  const anchor = useRef<string | null>(null)
  const pending = useRef<string | null>(null)
  useEffect(() => { if (open) pending.current = openEpisode ?? null }, [open, openEpisode])

  useEffect(() => {
    if (!open) return
    let live = true
    setError([])
    api<MapNode>(`/projects/${projectId}/map`).then((t) => { if (live) { setTree(t); setShown(new Set(['dataset'])); setSel(null) } }, (e) => live && setError(problemsOf(e)))
    return () => { live = false }
  }, [open, projectId, again])

  // open at an episode once the tree is here: list it (it may be past the first ones), load it, select it
  useEffect(() => {
    const id = pending.current
    if (!tree || !id) return
    pending.current = null
    void (async () => {
      try {
        let stub = find(tree, 'episodes/list')?.children.find((c) => c.episode === id)
        if (!stub) stub = (await api<{ episodes: MapNode[] }>(`/projects/${projectId}/map/episodes?find=${encodeURIComponent(id)}`)).episodes.find((e) => e.episode === id)
        if (!stub) { setLoadError([`Episode ${id} is not in this reading.`]); return }
        const ep = await api<MapNode>(`/projects/${projectId}/map/episode?id=${encodeURIComponent(id)}`)
        const full: MapNode = { ...ep, id: stub.id, episode: id, loaded: true }
        setTree((t) => t && replace(t, 'episodes/list', (l) => ({ ...l, children: l.children.some((c) => c.id === full.id) ? l.children.map((c) => (c.id === full.id ? full : c)) : [...l.children, full] })))
        setShown(new Set(['dataset', 'episodes', 'episodes/list', full.id]))
        setSel(full.id)
      } catch (e) { setLoadError(problemsOf(e)) }
    })()
  }, [tree, projectId])

  const toggle = useCallback(async (id: string) => {
    if (!tree) return
    const n = find(tree, id)
    if (!n || (!opens(n) && !shown.has(id))) return
    anchor.current = id
    if (shown.has(id)) { setShown((s) => { const t = new Set(s); t.delete(id); return t }); return }
    if (n.episode !== undefined && !n.loaded) {
      setLoading(id); setLoadError([])
      try {
        const ep = await api<MapNode>(`/projects/${projectId}/map/episode?id=${encodeURIComponent(n.episode)}`)
        setTree((t) => t && replace(t, id, () => ({ ...ep, id, episode: n.episode, loaded: true })))
      } catch (e) { setLoadError(problemsOf(e)); setLoading(null); return }
      setLoading(null)
    }
    setShown((s) => new Set(s).add(id))
  }, [tree, shown, projectId])

  const select = (id: string) => { setSel(id); setSheet(true) }
  const node = tree && sel ? find(tree, sel) : null

  const addEpisode = (stub: MapNode) => {
    setTree((t) => t && replace(t, 'episodes/list', (l) => (l.children.some((c) => c.id === stub.id) ? l : { ...l, children: [...l.children, stub] })))
    setShown((s) => new Set(s).add('dataset').add('episodes').add('episodes/list'))
    setSel(stub.id)
  }

  const save = (text: string, type: string, file: string) => {
    const url = URL.createObjectURL(new Blob([text], { type }))
    const a = document.createElement('a')
    a.href = url; a.download = file; document.body.appendChild(a); a.click(); a.remove()
    setTimeout(() => URL.revokeObjectURL(url), 1000)
  }
  const base = name.replace(/[^A-Za-z0-9]+/g, '-').replace(/^-|-$/g, '').toLowerCase() || 'dataset'
  const saveJson = () => tree && save(JSON.stringify(tree, null, 1), 'application/json', `${base}-reading-map.json`)
  const saveSvg = () => tree && save(svgText(layout(tree, shown), shown, sel), 'image/svg+xml', `${base}-reading-map.svg`)

  return (
    <Dialog open={open} wide className="dialog-map" title={`The reading of ${name}, as a map`} onClose={onClose} actions={<>
      <Button kind="quiet" disabled={!tree} onClick={saveJson} icon={<Download aria-hidden="true" />}>Download as JSON</Button>
      <Button kind="quiet" disabled={!tree} onClick={saveSvg} icon={<Download aria-hidden="true" />}>Download the map (SVG)</Button>
      <Button onClick={onClose}>Close</Button>
    </>}>
      {error.length > 0 && <Banner tone="problem" title="The map could not be loaded" lines={error}><Button kind="quiet" onClick={() => setAgain((n) => n + 1)}>Try again</Button></Banner>}
      {!tree && !error.length && <div className="pv-wait"><Thinking size={20} about="Drawing the map" /></div>}
      {tree && (
        <div className={`rm ${sheet && node ? 'has-sheet' : ''}`}>
          <div className="rm-bar">
            <ViewSwitch view={view} setView={setView} />
            <p className="quiet rm-hint">{view === 'map' ? 'Click a box to open it and see its details. Drag to move, scroll or pinch to zoom.' : 'Use the arrow keys to move and open, Enter to see details.'}</p>
          </div>
          <div className="rm-main">
            {view === 'map'
              ? <MapView tree={tree} shown={shown} sel={sel} loading={loading} anchor={anchor} onToggle={toggle} onSelect={select} />
              : <ListView tree={tree} shown={shown} sel={sel} loading={loading} onToggle={toggle} onSelect={select} />}
            <aside className="rm-side" aria-label="Details of the chosen node">
              <button type="button" className="icon-btn rm-sheet-close" aria-label="Close the details" onClick={() => setSheet(false)}><Xmark /></button>
              {loadError.length > 0 && <Banner tone="problem" title="That episode could not be loaded" lines={loadError} />}
              {node ? <Details tree={tree} node={node} projectId={projectId} onFound={addEpisode} onEditRule={onEditRule} /> : <p className="quiet">Choose a node to see where it is read from, how many facts it holds, and a real example.</p>}
            </aside>
          </div>
        </div>
      )}
    </Dialog>
  )
}

function ViewSwitch({ view, setView }: { view: View; setView: (v: View) => void }) {
  const name = useId()
  return (
    <fieldset className="seg rm-switch">
      <legend className="sr-only">How to show it</legend>
      <div>
        {(['map', 'list'] as View[]).map((v) => (
          <label key={v}><input type="radio" name={name} checked={view === v} onChange={() => setView(v)} /><span>{v === 'map' ? 'Map' : 'List'}</span></label>
        ))}
      </div>
    </fieldset>
  )
}

/* ------------------------------------------------------------------ details */

function Details({ tree, node, projectId, onFound, onEditRule }: { tree: MapNode; node: MapNode; projectId: string; onFound: (n: MapNode) => void; onEditRule?: (at: RuleAt) => void }) {
  const parent = parentOf(tree, node.id)
  return (
    <div className="rm-details">
      <p className="rm-kind">{KIND_WORDS[node.kind] ?? 'A node'}{parent ? <> in <strong>{parent.label}</strong></> : null}</p>
      <h3>{node.label}</h3>
      {node.count !== null && node.kind !== 'skipped' && <p className="rm-count"><strong>{node.count.toLocaleString()}</strong> {node.kind === 'episode' ? 'facts' : node.count === 1 ? 'found' : 'found'}</p>}
      {node.absent && node.count === 0 && <p className="rm-absent">None in this {node.kind === 'kind' && node.id.includes('/') ? 'episode' : 'dataset'}: the reading found nothing of this kind.</p>}
      {node.reason && <p><strong>The model’s reason:</strong> {node.reason}</p>}
      {node.note && <p>{node.kind === 'skipped' ? <><strong>In the data:</strong> {node.note}</> : node.note}</p>}
      {node.doubtful && <Banner tone="caution" lines={['The data does not bear this reason out. Check it at Gate 1 before approving.']} />}
      {node.read_from && node.read_from.length > 0 && (
        <section>
          <h4>Where it is read from</h4>
          <ul className="rm-rules">
            {node.read_from.map((r, i) => (
              <li key={i}>
                <p>{r.text}</p>
                {r.facts ? <p className="quiet">{r.facts.toLocaleString()} facts from the first episodes</p> : null}
                {r.example && <pre className="pv-out" tabIndex={0} aria-label="An example this rule read">{r.example}</pre>}
                {r.location && <p className="quiet">In the files: {r.location}</p>}
                {r.rule && onEditRule && <p><button type="button" className="text-btn" onClick={() => onEditRule(r.rule as RuleAt)}>Edit this rule</button></p>}
              </li>
            ))}
          </ul>
        </section>
      )}
      {node.example && (
        <section>
          <h4>One real example</h4>
          <pre className="pv-out" tabIndex={0} aria-label="One real example">{node.example}</pre>
          {node.location && <p className="quiet">In the files: {node.location}</p>}
        </section>
      )}
      {node.more > 0 && <p className="quiet">{node.children.length} shown here and {node.more.toLocaleString()} more.</p>}
      {onEditRule && node.id.startsWith('episodes') && !node.id.startsWith('episodes/list') && <p><button type="button" className="text-btn" onClick={() => onEditRule({ kind: 'episodes', number: 0 })}>Edit how episodes are read</button></p>}
      {node.id === 'episodes/list' && <FindEpisode projectId={projectId} onFound={onFound} />}
    </div>
  )
}

function FindEpisode({ projectId, onFound }: { projectId: string; onFound: (n: MapNode) => void }) {
  const [text, setText] = useState('')
  const [hits, setHits] = useState<{ total: number; episodes: MapNode[] } | null>(null)
  const [error, setError] = useState<string[]>([])
  const id = useId()
  const go = async () => {
    setError([])
    try { setHits(await api(`/projects/${projectId}/map/episodes?find=${encodeURIComponent(text.trim())}`)) } catch (e) { setError(problemsOf(e)) }
  }
  return (
    <section>
      <h4>Find an episode</h4>
      <form className="rm-find" onSubmit={(e) => { e.preventDefault(); go() }}>
        <label htmlFor={id} className="sr-only">Part of an episode’s id</label>
        <input id={id} className="input" value={text} maxLength={200} placeholder="Part of its id" onChange={(e) => setText(e.target.value)} />
        <Button kind="quiet" type="submit" icon={<Search aria-hidden="true" />}>Find</Button>
      </form>
      {error.length > 0 && <Banner tone="problem" lines={error} />}
      {hits && (
        <div role="status">
          <p className="quiet">{hits.total === 0 ? 'No episode id holds that.' : `${hits.total.toLocaleString()} found${hits.total > hits.episodes.length ? `, the first ${hits.episodes.length} shown` : ''}.`}</p>
          <ul className="rm-hits">{hits.episodes.map((e) => <li key={e.id}><button type="button" className="text-btn" onClick={() => onFound(e)}>{e.label}</button></li>)}</ul>
        </div>
      )}
    </section>
  )
}

/* ------------------------------------------------------------------ the list: an accessible outline */

function ListView({ tree, shown, sel, loading, onToggle, onSelect }: {
  tree: MapNode; shown: Set<string>; sel: string | null; loading: string | null
  onToggle: (id: string) => void; onSelect: (id: string) => void
}) {
  const rows = useMemo(() => outline(tree, shown), [tree, shown])
  const [focus, setFocus] = useState<string>(sel && rows.some((r) => r.id === sel) ? sel : rows[0].id)
  const refs = useRef<Record<string, HTMLLIElement | null>>({})
  const moved = useRef(false)
  useEffect(() => { if (!rows.some((r) => r.id === focus)) setFocus(rows[0].id) }, [rows, focus])
  useEffect(() => {  // a node chosen elsewhere (the map, or opening at an episode) becomes the list's place, in view
    if (sel && rows.some((r) => r.id === sel)) { setFocus(sel); refs.current[sel]?.scrollIntoView({ block: 'nearest' }) }
  }, [sel]) // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { if (moved.current) { refs.current[focus]?.focus(); moved.current = false } }, [focus, rows])
  const to = (id: string) => { moved.current = true; setFocus(id) }
  const keys = (e: KeyboardEvent, r: Row, i: number) => {
    const n = r.node
    const handled = () => { e.preventDefault(); e.stopPropagation() }
    switch (e.key) {
      case 'ArrowDown': handled(); if (rows[i + 1]) to(rows[i + 1].id); break
      case 'ArrowUp': handled(); if (rows[i - 1]) to(rows[i - 1].id); break
      case 'Home': handled(); to(rows[0].id); break
      case 'End': handled(); to(rows[rows.length - 1].id); break
      case 'ArrowRight':
        handled()
        if (n && opens(n) && !shown.has(n.id)) onToggle(n.id)
        else if (n && shown.has(n.id) && rows[i + 1]) to(rows[i + 1].id)
        break
      case 'ArrowLeft':
        handled()
        if (n && shown.has(n.id)) onToggle(n.id)
        else if (r.parent) to(r.parent.id)
        break
      case 'Enter': case ' ':
        handled()
        if (n) { onSelect(n.id); if (e.key === 'Enter' && (opens(n) || shown.has(n.id))) onToggle(n.id) }
        break
    }
  }
  return (
    <ul className="rm-list" role="tree" aria-label="The reading, as an outline">
      {rows.map((r, i) => {
        const n = r.node
        const canOpen = n ? opens(n) || shown.has(n.id) : false
        return (
          <li key={r.id} ref={(el) => { refs.current[r.id] = el }} role="treeitem" aria-level={r.level} aria-setsize={r.size} aria-posinset={r.pos}
            aria-expanded={canOpen ? shown.has(r.id) : undefined} aria-selected={sel === r.id} aria-busy={loading === r.id || undefined}
            tabIndex={focus === r.id ? 0 : -1} className={`rm-row ${n?.absent ? 'is-absent' : ''} ${sel === r.id ? 'is-sel' : ''} ${n ? '' : 'is-more'} ${n?.doubtful ? 'is-doubt' : ''}`}
            style={{ paddingLeft: `calc(${r.level - 1} * 1.15rem + 0.4rem)` }}
            onKeyDown={(e) => keys(e, r, i)} onFocus={() => setFocus(r.id)}
            onClick={(e) => { e.stopPropagation(); if (n) { onSelect(n.id); if (canOpen) onToggle(n.id) } }}>
            <span className="rm-tw" aria-hidden="true">{canOpen ? (shown.has(r.id) ? '▾' : '▸') : ''}</span>
            <span className="rm-label">{n ? n.label : `and ${r.more?.toLocaleString()} more`}</span>
            {n && <span className="rm-n">{n.absent && n.count === 0 ? 'none' : countWord(n)}</span>}
          </li>
        )
      })}
    </ul>
  )
}

/* ------------------------------------------------------------------ the map: a horizontal tree with pan and zoom */

type T = { x: number; y: number; k: number }

function MapView({ tree, shown, sel, loading, anchor, onToggle, onSelect }: {
  tree: MapNode; shown: Set<string>; sel: string | null; loading: string | null
  anchor: React.MutableRefObject<string | null>
  onToggle: (id: string) => void; onSelect: (id: string) => void
}) {
  const lay = useMemo(() => layout(tree, shown), [tree, shown])
  const box = useRef<HTMLDivElement>(null)
  const [t, setT] = useState<T | null>(null)
  const last = useRef(lay)

  // start with the root at the left, centred
  useLayoutEffect(() => {
    if (t || !box.current) return
    const root = lay.nodes.find((p) => p.row.level === 1)!
    setT({ x: 24, y: box.current.clientHeight / 2 - root.y, k: 1 })
  }, [t, lay])
  // keep the node just opened or closed where it was on screen
  useLayoutEffect(() => {
    const id = anchor.current
    if (id && t) {
      const before = last.current.nodes.find((p) => p.row.id === id)
      const after = lay.nodes.find((p) => p.row.id === id)
      if (before && after) setT({ ...t, x: t.x + (before.x - after.x) * t.k, y: t.y + (before.y - after.y) * t.k })
      anchor.current = null
    }
    last.current = lay
  }, [lay]) // eslint-disable-line react-hooks/exhaustive-deps

  const zoomAt = (factor: number, cx: number, cy: number) => setT((v) => {
    if (!v) return v
    const k = Math.min(2.5, Math.max(0.2, v.k * factor))
    return { k, x: cx - ((cx - v.x) * k) / v.k, y: cy - ((cy - v.y) * k) / v.k }
  })
  const reveal = (p: Placed) => setT((v) => {
    const b = box.current
    if (!v || !b) return v
    const left = v.x + p.x * v.k, right = v.x + (p.x + BOX_W) * v.k, top = v.y + (p.y - BOX_H / 2) * v.k, bottom = v.y + (p.y + BOX_H / 2) * v.k
    if (left >= 8 && right <= b.clientWidth - 56 && top >= 8 && bottom <= b.clientHeight - 8) return v
    return { ...v, x: b.clientWidth / 2 - (p.x + BOX_W / 2) * v.k, y: b.clientHeight / 2 - p.y * v.k }
  })
  useEffect(() => {
    const p = sel ? lay.nodes.find((q) => q.row.id === sel) : null
    if (p && t) reveal(p)
  }, [sel, lay]) // eslint-disable-line react-hooks/exhaustive-deps
  const centre = () => { const b = box.current!; return [b.clientWidth / 2, b.clientHeight / 2] as const }
  const fit = () => {
    const b = box.current!
    const k = Math.min(1.2, Math.max(0.2, Math.min((b.clientWidth - 48) / lay.width, (b.clientHeight - 48) / (lay.height + BOX_H))))
    setT({ k, x: 24, y: (b.clientHeight - lay.height * k) / 2 })
  }

  // wheel zoom needs a listener that may prevent scrolling
  useEffect(() => {
    const b = box.current
    if (!b) return
    const wheel = (e: WheelEvent) => {
      e.preventDefault()
      const r = b.getBoundingClientRect()
      zoomAt(Math.exp(-e.deltaY * 0.0015), e.clientX - r.left, e.clientY - r.top)
    }
    b.addEventListener('wheel', wheel, { passive: false })
    return () => b.removeEventListener('wheel', wheel)
  }, [])

  // drag to pan, two fingers to pinch
  const points = useRef(new Map<number, { x: number; y: number }>())
  const start = useRef<{ t: T; d: number; mx: number; my: number } | null>(null)
  const here = (e: RPointerEvent) => { const r = box.current!.getBoundingClientRect(); return { x: e.clientX - r.left, y: e.clientY - r.top } }
  const begin = () => {
    const p = [...points.current.values()]
    if (!t || !p.length) { start.current = null; return }
    const mx = p.reduce((s, q) => s + q.x, 0) / p.length, my = p.reduce((s, q) => s + q.y, 0) / p.length
    const d = p.length > 1 ? Math.hypot(p[0].x - p[1].x, p[0].y - p[1].y) : 0
    start.current = { t, d, mx, my }
  }
  const down = (e: RPointerEvent) => {
    if ((e.target as Element).closest('.rm-node, button')) return  // boxes and the zoom buttons take their own clicks
    box.current!.setPointerCapture(e.pointerId)
    points.current.set(e.pointerId, here(e)); begin()
  }
  const move = (e: RPointerEvent) => {
    if (!points.current.has(e.pointerId) || !start.current) return
    points.current.set(e.pointerId, here(e))
    const p = [...points.current.values()], s = start.current
    const mx = p.reduce((a, q) => a + q.x, 0) / p.length, my = p.reduce((a, q) => a + q.y, 0) / p.length
    if (p.length > 1 && s.d > 0) {
      const k = Math.min(2.5, Math.max(0.2, s.t.k * Math.hypot(p[0].x - p[1].x, p[0].y - p[1].y) / s.d))
      setT({ k, x: mx - ((s.mx - s.t.x) * k) / s.t.k, y: my - ((s.my - s.t.y) * k) / s.t.k })
    } else setT({ ...s.t, x: s.t.x + mx - s.mx, y: s.t.y + my - s.my })
  }
  const up = (e: RPointerEvent) => { points.current.delete(e.pointerId); begin() }

  return (
    <div className="rm-map" ref={box} onPointerDown={down} onPointerMove={move} onPointerUp={up} onPointerCancel={up}
      onScroll={(e) => { e.currentTarget.scrollTop = 0; e.currentTarget.scrollLeft = 0 }}>
      <div className="rm-zoom" role="group" aria-label="Zoom">
        <button type="button" className="icon-btn" aria-label="Zoom in" onClick={() => zoomAt(1.25, ...centre())}><ZoomIn /></button>
        <button type="button" className="icon-btn" aria-label="Zoom out" onClick={() => zoomAt(0.8, ...centre())}><ZoomOut /></button>
        <button type="button" className="icon-btn" aria-label="Fit the whole map" onClick={fit}><Frame /></button>
      </div>
      <svg width="100%" height="100%" role="group" aria-label="The reading, as a map. The List view shows the same as an outline.">
        {t && <g transform={`translate(${t.x},${t.y}) scale(${t.k})`}><Drawing lay={lay} shown={shown} sel={sel} loading={loading} onToggle={onToggle} onSelect={onSelect} onFocusBox={reveal} /></g>}
      </svg>
    </div>
  )
}

const INK = '#2a1d24', INK2 = '#66565e', PLUM = '#5f264a', LINE = '#d9cfcd', PAPER = '#f8f6f5', TINT = '#f3eaef', WARN = '#a15c07'

/** The tree's boxes and lines. Interactive in the window; plain when drawn for the SVG download. */
function Drawing({ lay, shown, sel, loading, onToggle, onSelect, onFocusBox }: {
  lay: ReturnType<typeof layout>; shown: Set<string>; sel: string | null; loading?: string | null
  onToggle?: (id: string) => void; onSelect?: (id: string) => void; onFocusBox?: (p: Placed) => void
}) {
  const live = Boolean(onSelect)
  return (
    <g fontFamily="'DM Sans', 'Segoe UI', Arial, sans-serif" fontSize={13}>
      {lay.links.map(([a, b]) => {
        const x1 = a.x + BOX_W, x2 = b.x, mid = (x1 + x2) / 2
        return <path key={`${a.row.id}>${b.row.id}`} d={`M${x1},${a.y} C${mid},${a.y} ${mid},${b.y} ${x2},${b.y}`} fill="none" stroke={LINE} strokeWidth={1.4} />
      })}
      {lay.nodes.map((p) => <Box key={p.row.id} p={p} isOpen={shown.has(p.row.id)} sel={sel} loading={loading} live={live} onToggle={onToggle} onSelect={onSelect} onFocusBox={onFocusBox} />)}
    </g>
  )
}

function Box({ p, isOpen, sel, loading, live, onToggle, onSelect, onFocusBox }: { p: Placed; isOpen: boolean; sel: string | null; loading?: string | null; live: boolean; onToggle?: (id: string) => void; onSelect?: (id: string) => void; onFocusBox?: (p: Placed) => void }) {
  const n = p.row.node
  if (!n) return <text x={p.x + 10} y={p.y + 4} fill={INK2} fontStyle="italic">{`and ${p.row.more?.toLocaleString()} more`}</text>
  const canOpen = opens(n) || isOpen
  const on = sel === n.id
  const count = n.absent && n.count === 0 ? 'none' : countWord(n)
  const act = () => { onSelect?.(n.id); if (canOpen) onToggle?.(n.id) }
  const shownLabel = cut(n.label, count ? 27 : 33), shownCount = cut(count, 10)
  // the spoken name starts with exactly the words on the box; a label cut short is then given in full
  const name = `${shownLabel}${shownCount ? ` ${shownCount}` : ''}${shownLabel !== n.label ? `, ${n.label}` : ''}`
  const extra = live ? {
    className: 'rm-node', role: 'button', tabIndex: 0, 'aria-label': name,
    onFocus: () => onFocusBox?.(p),
    'aria-expanded': canOpen ? isOpen : undefined,
    onClick: (e: React.MouseEvent) => { e.stopPropagation(); act() },
    onKeyDown: (e: React.KeyboardEvent) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); act() } },
  } : {}
  return (
    <g transform={`translate(${p.x},${p.y - BOX_H / 2})`} {...extra}>
      {!live && <title>{n.label}{count ? ` (${count})` : ''}</title>}
      <rect width={BOX_W} height={BOX_H} rx={9} fill={n.absent ? PAPER : on ? TINT : '#ffffff'} stroke={on ? PLUM : n.doubtful ? WARN : n.absent ? LINE : '#cbbfc4'}
        strokeWidth={on ? 2 : 1} strokeDasharray={n.absent ? '4 3' : undefined} />
      <text y={BOX_H / 2 + 4.5}>
        <tspan x={12} fill={n.absent ? INK2 : p.row.level <= 2 ? PLUM : INK} fontWeight={p.row.level <= 2 ? 700 : 500}>{shownLabel}</tspan>
        {shownCount && <tspan x={BOX_W - (canOpen ? 30 : 12)} textAnchor="end" fill={INK2}>{` ${shownCount}`}</tspan>}
      </text>
      {canOpen && (
        <g aria-hidden="true" transform={`translate(${BOX_W - 17},${BOX_H / 2})`}>
          <circle r={8} fill={n.absent ? PAPER : TINT} stroke={PLUM} strokeWidth={1} />
          {loading === n.id
            ? <circle r={2.2} fill={PLUM} />
            : <path d={isOpen ? 'M-4,0 H4' : 'M-4,0 H4 M0,-4 V4'} stroke={PLUM} strokeWidth={1.6} strokeLinecap="round" />}
        </g>
      )}
    </g>
  )
}

/** The map as a standalone SVG picture, with every open node as it is in the window. */
function svgText(lay: ReturnType<typeof layout>, shown: Set<string>, sel: string | null): string {
  const pad = 24
  const w = lay.width + pad * 2, h = lay.height + BOX_H + pad * 2
  const div = document.createElement('div')
  const root = createRoot(div)
  flushSync(() => root.render(
    <svg xmlns="http://www.w3.org/2000/svg" width={w} height={h} viewBox={`${-pad} ${-pad - BOX_H / 2} ${w} ${h}`}>
      <rect x={-pad} y={-pad - BOX_H / 2} width={w} height={h} fill={PAPER} />
      <Drawing lay={lay} shown={shown} sel={sel} />
    </svg>,
  ))
  const text = div.innerHTML
  root.unmount()
  return `<?xml version="1.0" encoding="UTF-8"?>\n${text}`
}
