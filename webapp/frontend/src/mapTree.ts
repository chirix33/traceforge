/** The reading map's data, apart from any view of it: the tree, which nodes are open, and the
 *  two ways of laying it out (a flat outline for the list, positions for the map). Point 3.2
 *  (editing the plan through forms) can reuse these without the views. */

export type ReadFrom = { text: string; example?: string | null; location?: string | null; facts?: number; rule?: { kind: string; number: number } | null }
export type MapNode = {
  id: string; label: string; kind: string; count: number | null; absent: boolean
  children: MapNode[]; more: number
  note?: string; reason?: string; doubtful?: boolean
  read_from?: ReadFrom[]; example?: string; location?: string
  episode?: string; loaded?: boolean
}

/** Whether a node can open: it has children, or an episode to load. */
export const opens = (n: MapNode) => n.children.length > 0 || (n.episode !== undefined && !n.loaded)

export function find(root: MapNode, id: string): MapNode | null {
  if (root.id === id) return root
  for (const c of root.children) {
    const hit = find(c, id)
    if (hit) return hit
  }
  return null
}

export function parentOf(root: MapNode, id: string): MapNode | null {
  for (const c of root.children) {
    if (c.id === id) return root
    const hit = parentOf(c, id)
    if (hit) return hit
  }
  return null
}

/** A copy of the tree with one node replaced. */
export function replace(root: MapNode, id: string, make: (n: MapNode) => MapNode): MapNode {
  if (root.id === id) return make(root)
  return { ...root, children: root.children.map((c) => replace(c, id, make)) }
}

/** One row of the outline: a node, or the "and N more" line after a node's shown children. */
export type Row = { node: MapNode | null; more?: number; parent: MapNode | null; level: number; pos: number; size: number; id: string }

export function outline(root: MapNode, open: Set<string>): Row[] {
  const rows: Row[] = []
  const walk = (n: MapNode, parent: MapNode | null, level: number, pos: number, size: number) => {
    rows.push({ node: n, parent, level, pos, size, id: n.id })
    if (!open.has(n.id)) return
    const size2 = n.children.length + (n.more ? 1 : 0)
    n.children.forEach((c, i) => walk(c, n, level + 1, i + 1, size2))
    if (n.more) rows.push({ node: null, more: n.more, parent: n, level: level + 1, pos: size2, size: size2, id: `${n.id}/__more` })
  }
  walk(root, null, 1, 1, 1)
  return rows
}

/** Positions for a horizontal tree: columns by depth, leaves one row each, a parent centred on its children. */
export type Placed = { row: Row; x: number; y: number }
export const COL = 300, ROW = 46, BOX_W = 250, BOX_H = 34

export function layout(root: MapNode, open: Set<string>): { nodes: Placed[]; links: [Placed, Placed][]; width: number; height: number } {
  const nodes: Placed[] = []
  const links: [Placed, Placed][] = []
  let next = 0
  const place = (row: Row): Placed => {
    const n = row.node
    const kids: Placed[] = []
    if (n && open.has(n.id)) {
      const size = n.children.length + (n.more ? 1 : 0)
      n.children.forEach((c, i) => kids.push(place({ node: c, parent: n, level: row.level + 1, pos: i + 1, size, id: c.id })))
      if (n.more) kids.push(place({ node: null, more: n.more, parent: n, level: row.level + 1, pos: size, size, id: `${n.id}/__more` }))
    }
    const y = kids.length ? (kids[0].y + kids[kids.length - 1].y) / 2 : (next++) * ROW
    const me = { row, x: (row.level - 1) * COL, y }
    nodes.push(me)
    kids.forEach((k) => links.push([me, k]))
    return me
  }
  place({ node: root, parent: null, level: 1, pos: 1, size: 1, id: root.id })
  const depth = Math.max(...nodes.map((p) => p.row.level))
  return { nodes, links, width: (depth - 1) * COL + BOX_W, height: Math.max(1, next) * ROW }
}

/** The plain words for what a node is. */
export const KIND_WORDS: Record<string, string> = {
  dataset: 'The dataset', kind: 'A kind of fact', type: 'One type', field: 'What it carries', list: 'A list',
  episode: 'One episode', item: 'One item', fact: 'One fact', skipped: 'A field it did not read',
}

export const countWord = (n: MapNode) => {
  if (n.count === null) return ''
  if (n.kind === 'episode') return `${n.count.toLocaleString()} facts`
  if (n.kind === 'skipped') return ''
  return n.count.toLocaleString()
}
