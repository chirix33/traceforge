import { useEffect, useId, useState } from 'react'
import { ArrowLeft, NetworkRight, Search } from 'iconoir-react'
import { api, problemsOf } from './api'
import { Banner, Button, Dialog, FAMILIES, Thinking } from './ui'

/* Which parts of the dataset support a question family: where the proof lives across the files, which
 * episodes support it and why, and one episode's checks and facts. Read-only. */

type Supporting = { id: string; why: string }
type Other = { id: string; requirement: string; text: string; reason: string }
type Lists = { supporting: { total: number; episodes: Supporting[] }; others: { total: number; episodes: Other[] } }
type Overview = Lists & {
  family: string; status: string; eligible: number; total: number; summary: string; evidence_rule: string
  requirements: { id: string; kind: string; text: string; passed: number; of: number }[]
  files: { file: string; field: string; count: number; what: string }[]; more: number; facts: number
}
type Check = { id: string; kind: string; text: string; status: 'passed' | 'failed' | 'not checked'; detail: string; caveat: string | null }
type EpisodeView = {
  id: string; eligible: boolean; checks: Check[]; evidence_rule: string; facts: number
  files: { file: string; count: number; more: number; facts: { what: string; label: string; where: string | null; episode: string }[] }[]
}

const n = (x: number) => x.toLocaleString()

/** `open` is apart from `family`, so the window keeps its place (an opened episode) while the map is shown. */
export function EvidenceWindow({ projectId, family, open, onClose, onOpenInMap }: {
  projectId: string; family: string | null; open: boolean; onClose: () => void; onOpenInMap: (episode: string) => void
}) {
  const [data, setData] = useState<Overview | null>(null)
  const [error, setError] = useState<string[]>([])
  const [again, setAgain] = useState(0)
  const [lists, setLists] = useState<Lists | null>(null)
  const [find, setFind] = useState('')
  const [ep, setEp] = useState<string | null>(null)
  useEffect(() => {
    if (!family) return
    let live = true
    setData(null); setError([]); setLists(null); setFind(''); setEp(null)
    api<Overview>(`/projects/${projectId}/evidence/${family}`).then((d) => { if (live) { setData(d); setLists(d) } }, (e) => live && setError(problemsOf(e)))
    return () => { live = false }
  }, [family, projectId, again])
  const name = family ? FAMILIES[family as keyof typeof FAMILIES]?.name ?? family : ''
  const search = async (text: string) => {
    try { setLists(await api<Lists>(`/projects/${projectId}/evidence/${family}/episodes?find=${encodeURIComponent(text.trim())}`)) } catch (e) { setError(problemsOf(e)) }
  }
  return (
    <Dialog open={open && family !== null} wide className="dialog-plan dialog-ev" title={`The evidence for ${name.toLowerCase()} questions`} onClose={onClose}
      actions={<Button onClick={onClose}>Close</Button>}>
      {error.length > 0 && <Banner tone="problem" title="This could not be loaded" lines={error}><Button kind="quiet" onClick={() => setAgain((x) => x + 1)}>Try again</Button></Banner>}
      {!data && !error.length && <div className="pv-wait"><Thinking size={20} about="Gathering the evidence" /></div>}
      {data && lists && (ep
        ? <Episode projectId={projectId} family={data.family} id={ep} onBack={() => setEp(null)} onOpenInMap={onOpenInMap} />
        : (
          <div className="ev">
            <p className="ev-sum"><strong>{n(data.eligible)} of {n(data.total)} episodes</strong> support it. {data.summary}</p>
            <p className="quiet">Counted as this family’s evidence: {data.evidence_rule}. Nothing here changes the report.</p>
            <section aria-labelledby="ev-files">
              <h3 id="ev-files">Where the proof lives</h3>
              {data.files.length === 0
                ? <p className="quiet">No episode supports this family, so nothing in your files proves it yet.</p>
                : (
                  <div className="ev-table-wrap" tabIndex={0} role="region" aria-label="Files and fields that hold the evidence">
                    <table className="pe-table ev-table">
                      <thead><tr><th scope="col">File</th><th scope="col">Field</th><th scope="col">What it holds</th><th scope="col">Count</th></tr></thead>
                      <tbody>{data.files.map((f, i) => <tr key={i}><th scope="row"><code>{f.file}</code></th><td><code>{f.field || '—'}</code></td><td>{f.what}</td><td>{n(f.count)}</td></tr>)}</tbody>
                    </table>
                  </div>
                )}
              {data.more > 0 && <p className="quiet">and {n(data.more)} more fields.</p>}
              {data.facts > 0 && <p className="quiet">{n(data.facts)} facts in all, over the supporting episodes.</p>}
            </section>
            <section aria-labelledby="ev-eps">
              <h3 id="ev-eps">Episodes</h3>
              <form className="rm-find" onSubmit={(e) => { e.preventDefault(); search(find) }}>
                <label className="sr-only" htmlFor="ev-find">Part of an episode’s id</label>
                <input id="ev-find" className="input" value={find} maxLength={200} placeholder="Find an episode by id" onChange={(e) => setFind(e.target.value)} />
                <Button kind="quiet" type="submit" icon={<Search aria-hidden="true" />}>Find</Button>
              </form>
              <div role="status" className="sr-only">{find ? `${lists.supporting.total} supporting and ${lists.others.total} other episodes found` : ''}</div>
              <h4>Supporting ({n(lists.supporting.total)})</h4>
              {lists.supporting.episodes.length === 0 && <p className="quiet">None.</p>}
              <ul className="ev-list">
                {lists.supporting.episodes.map((e) => (
                  <li key={e.id}><button type="button" className="ev-ep" onClick={() => setEp(e.id)}><strong>{e.id}</strong><span>{e.why || 'passes every check'}</span></button></li>
                ))}
              </ul>
              {lists.supporting.total > lists.supporting.episodes.length && <p className="quiet">and {n(lists.supporting.total - lists.supporting.episodes.length)} more: find one by its id.</p>}
              <h4>Not supporting ({n(lists.others.total)})</h4>
              {lists.others.episodes.length === 0 && <p className="quiet">None: every episode supports it.</p>}
              <ul className="ev-list">
                {lists.others.episodes.map((e) => (
                  <li key={e.id}><button type="button" className="ev-ep is-no" onClick={() => setEp(e.id)}><strong>{e.id}</strong><span>Fails “{e.text}”: {e.reason}</span></button></li>
                ))}
              </ul>
              {lists.others.total > lists.others.episodes.length && <p className="quiet">and {n(lists.others.total - lists.others.episodes.length)} more: find one by its id.</p>}
            </section>
          </div>
        ))}
    </Dialog>
  )
}

const WORD: Record<Check['status'], string> = { passed: 'Passed', failed: 'Failed', 'not checked': 'Not checked' }

function Episode({ projectId, family, id, onBack, onOpenInMap }: { projectId: string; family: string; id: string; onBack: () => void; onOpenInMap: (episode: string) => void }) {
  const [v, setV] = useState<EpisodeView | null>(null)
  const [error, setError] = useState<string[]>([])
  const head = useId()
  useEffect(() => {
    let live = true
    setV(null); setError([])
    api<EpisodeView>(`/projects/${projectId}/evidence/${family}/episode?id=${encodeURIComponent(id)}`).then((d) => live && setV(d), (e) => live && setError(problemsOf(e)))
    return () => { live = false }
  }, [projectId, family, id])
  useEffect(() => { document.getElementById(head)?.focus() }, [head, v])
  return (
    <div className="ev">
      <p><button type="button" className="text-btn with-icon" onClick={onBack}><ArrowLeft aria-hidden="true" />All episodes</button></p>
      <h3 id={head} tabIndex={-1}>Episode {id}</h3>
      {error.length > 0 && <Banner tone="problem" lines={error} />}
      {!v && !error.length && <div className="pv-wait"><Thinking size={20} about="Opening the episode" /></div>}
      {v && (
        <>
          <p className="ev-sum">{v.eligible ? 'It supports this family.' : 'It does not support this family.'}</p>
          <section aria-label="Each requirement">
            <h4>Each requirement</h4>
            <ul className="ev-checks">
              {v.checks.map((c) => (
                <li key={c.id} className={`is-${c.status.replace(' ', '-')}`}>
                  <span className="ev-mark">{WORD[c.status]}</span>
                  <div><strong>{c.text}</strong>{c.kind === 'quality' && <em> (quality)</em>}
                    {c.detail && <p>{c.detail}</p>}
                    {c.caveat && <p className="quiet">Limit: {c.caveat}</p>}
                    {c.status === 'not checked' && <p className="quiet">Not checked, because a required check before it failed.</p>}</div>
                </li>
              ))}
            </ul>
          </section>
          <section aria-label="Where in your files">
            <h4>Where in your files</h4>
            {v.facts === 0
              ? <p className="quiet">{v.eligible ? 'No facts of this family were found.' : 'Not supporting, so no questions of this family draw on it.'}</p>
              : <p className="quiet">{n(v.facts)} facts that questions of this family draw on ({v.evidence_rule}).</p>}
            {v.files.map((f) => (
              <div key={f.file} className="ev-file">
                <h5><code>{f.file}</code> <span className="pv-count">{n(f.count)} {f.count === 1 ? 'fact' : 'facts'}</span></h5>
                <ul className="ev-facts">
                  {f.facts.map((x, i) => (
                    <li key={i}><span className="ev-what">{x.what}{x.episode !== id && <> ({x.episode})</>}</span><span>{x.label}</span>{x.where && <small>{x.where}</small>}</li>
                  ))}
                </ul>
                {f.more > 0 && <p className="quiet">and {n(f.more)} more in this file.</p>}
              </div>
            ))}
          </section>
          <p><button type="button" className="text-btn with-icon" onClick={() => onOpenInMap(id)}><NetworkRight aria-hidden="true" />Open this episode in the reading map</button></p>
        </>
      )}
    </div>
  )
}
