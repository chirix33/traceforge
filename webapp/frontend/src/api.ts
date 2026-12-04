export type Family = 'direct' | 'predictive' | 'counterfactual' | 'explanation' | 'clarification'
export type Provider = { id: string; label: string; host: string; model: string; available: boolean; left: number | null }
export type Health = {
  stamp: string
  providers: Provider[]
  email: boolean
  limits: { upload_mb: number; live_episodes: number; keep_hours: number; review_days: number; run_cap_usd: number }
  admin: { available: boolean; until: number | null; hours: number; run_cap_usd: number; daily_usd: number }
  attestation: string
}
export type Sample = {
  id: string; title: string; domain: string; shape: string; blurb: string; origin: string; license: string
  recorded_on: string; correction?: string; note?: string
}
export type Project = {
  id: string; name: string; domain: string; source: 'upload' | 'sample'; sample: Sample | null; created: number
  shape: { tables: { id: string; file: string; rows: number }[]; documents: number } | null
  reading: { mode: 'live' | 'replay'; model: string; host: string; tier: string; recorded?: string; seconds?: number; usd?: number | null; stamp?: string; sent_chars?: number } | null
  stamp: string; job: { kind: string; status: string; error: string | null } | null; state: string | null; interrupted: boolean
  attempt?: number; review_digest?: string; mapping_digest?: string
  history?: { at: string; kind: string; by: string | null; code: string | null }[]
  items_id?: string | null; open_review?: string | null
  /** current: of the newest item set as it stands; an earlier set's review or package is kept on record only */
  reviews?: Record<string, { route: string; status: string; outcome: string | null; families: Record<string, string>; item_set: string; current: boolean }>
  packages?: Record<string, { status: string; items: number; item_set: string; current: boolean }>
}
export type JobEvent = {
  n: number; t: number; kind: 'thinking' | 'step' | 'result' | 'phase' | 'call'
  step?: number; tool?: string; reason?: string; argument?: string | null; text?: string; name?: string; total?: number; call?: number; phase?: string
}
export type JobView = { kind: string; status: 'running' | 'done' | 'failed' | 'stopped'; error: string | null; started: number; elapsed: number; events: JobEvent[] } | null
export type Card = {
  summary: string | null; status: string | null; context: string | null; context_use: string | null
  choices: { name: string; value: string }[]
  rules: { kind: string; number: number; reads: string; example: string | null; location: string | null; facts: number }[]
  confirm: string[]; flags: string[]; warnings: string[]
  merge: { key: string; records: number; now: number; after: number; errors: number; evidence: string } | null
  not_read: { field: string; reason: string; data: { rows: number; filled: number; values: [string, number][]; distinct: number; contradicted: boolean } | null }[]
  findings: { severity: string; code: string; count: number; message: string; text: string; counted: boolean }[]
  edits: number; ok: boolean; errors: number; episodes: number; review_digest: string; mapping_digest: string
  plan: unknown; correction: string | null; has_text: boolean
}
export type Verdict = {
  family: Family; status: 'supported' | 'supported_with_caveats' | 'not_supported'; eligible: number; total: number; summary: string
  caveats: string[]; unlock: string[]; weaknesses: { id: string; text: string; example: string | null }[]
  requirements: { id: string; kind: string; text: string; passed: number; of: number; example: string | null }[]
}
export type Report = { digest: string; episodes: number; alternatives: number; families: Verdict[] }
export type Items = {
  id: string; total: number; counts: Record<string, { items: number; episodes: number; skipped: number }>
  examples: Record<string, { question: string; rule: string; episode: string; answer: string; answer_cut: boolean }>; seal: string; private_facts: number; public_facts: number
  facts: { family: string; public: SealFact; sealed: SealFact } | null; cut_episodes: number; reruns: number
  episodes: number; writer: string | null; sentences: string[]; accepted: number; skips: { family: string; reason: string }[]
}
export type PacketItem = {
  id: string; position: number; family: Family; question: string
  episode: string; records: { name: string; anchor: string }[]
  spec: { type: string; unit: string | null; rule: string; options: string[] | null }
  supplied: { condition: string; entity: string | null; quantity: string | null; time: number | null; value: unknown; unit: string | null }[]
  answer: string; claims: string[]; withheld: { selector: string; question: string } | null
  completions: { value: string | number; answer: string }[]
  quality: { status: string; evidence: string; notes: string[] }
  facts: { name: string; roles: string[]; visibility: string; evidence: { at: string; text: string; derived: boolean }[] }[]
  more_facts: number
}
export type Packet = {
  review_id: string; digest: string; route: string; items: PacketItem[]; instructions: string
  categories: Record<string, string>; family_notes: Record<string, string>; attestation: string
}
export type Decision = {
  outcome: 'packageable' | 'nothing-passed' | 'back-to-gate1'; route: string; by: string; at: string; note: string | null
  families: { family: Family; sampled: number; errors: number; outcome: string; reason: string }[]
}
export type PackageInfo = {
  id: string; status: string; items: number; public_manifest: string; private_manifest: string; stamp: string
  halves: Record<'public' | 'private', { path: string; size: number }[]>; datasheet: string
}

export class ApiError extends Error {
  problems: string[]
  status: number
  constructor(status: number, problems: string[]) {
    super(problems.join(' '))
    this.status = status
    this.problems = problems
  }
}

export async function api<T>(path: string, body?: unknown, init: RequestInit = {}): Promise<T> {
  let res: Response
  try {
    res = await fetch('/api' + path, {
      ...init,
      method: init.method ?? (body === undefined ? 'GET' : 'POST'),
      headers: body instanceof FormData || body === undefined ? init.headers : { 'Content-Type': 'application/json', ...init.headers },
      body: body instanceof FormData ? body : body === undefined ? undefined : JSON.stringify(body),
    })
  } catch {
    throw new ApiError(0, ['The server could not be reached. Check your connection and try again.'])
  }
  const data = await res.json().catch(() => null)
  if (!res.ok) {
    const problems = data?.problems ?? (Array.isArray(data?.detail) ? ['Please check the form and try again.'] : ['That did not work. Please try again.'])
    throw new ApiError(res.status, problems)
  }
  return data as T
}

export const problemsOf = (e: unknown): string[] => (e instanceof ApiError ? e.problems : ['That did not work. Please try again.'])

let healthOnce: Promise<Health> | null = null
/** First call of the page: it also sets the visitor's cookie, so nothing else may race it. */
export const health = (fresh = false) => {
  if (!healthOnce || fresh) {
    healthOnce = api<Health>('/health').catch((e) => {
      healthOnce = null
      throw e
    })
  }
  return healthOnce
}

/** One value of a preview tree, as the server shortens it. */
export type PNode =
  | { s: string; cut?: number } | { n: number } | { b: boolean } | { z: null }
  | { l: PNode[]; more: number } | { o: [string, PNode][]; more: number } | { deep: 'list' | 'object'; size: number }
export type PreviewTable = {
  id: string; file: string; sheet: string | null; rows: number; shown: number
} & ({ view: 'tree'; records: PNode[] } | { view: 'grid'; columns: string[]; more_columns: number; cells: string[][] })
export type Preview = {
  dataset: string; description: string | null; license: string | null; source_url: string | null
  files: { path: string; kind: 'table' | 'documents'; bytes: number; rows?: number; count?: number; table?: string; sheet?: string | null }[]
  tables: PreviewTable[]
  documents: { count: number; bytes: number; items: { id: string; path: string; bytes: number }[]; first: { id: string; path: string; chars: number; excerpt: string; cut: boolean } | null } | null
  limits: { records: number; list_items: number; text: number; depth: number; excerpt: number }
}

/** What the reading model would see, at both consent levels, from the core's own reading tools. */
export type Tiered = { shapes: string; samples: string }
export type ModelView = {
  start: Tiered
  tables: { id: string; file: string; fields: Tiered; sample: Tiered }[]
  document: ({ id: string } & Tiered) | null
  has_description: boolean
}

export type SealFact = { label: string; episode: string; key: string; episode_id: string }
