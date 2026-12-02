import { useId, useState } from 'react'
import { createPortal } from 'react-dom'
import { api, problemsOf, type Health } from './api'
import { Banner, Button, Dialog } from './ui'

const clock = (t: number) => new Date(t * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })

/** "I have the admin password": the host's own recording. The server decides who is admin; this only asks. */
export function AdminControl({ health, onChange }: { health: Health; onChange: () => void }) {
  const [open, setOpen] = useState(false)
  const [password, setPassword] = useState('')
  const [error, setError] = useState<string[]>([])
  const [busy, setBusy] = useState(false)
  const id = useId()
  if (!health.admin.available) return null
  const until = health.admin.until
  const unlock = async () => {
    setBusy(true); setError([])
    try { await api('/admin', { password }); setOpen(false); setPassword(''); onChange() } catch (e) { setError(problemsOf(e)) }
    setBusy(false)
  }
  const off = async () => { try { await api('/admin', undefined, { method: 'DELETE' }) } finally { onChange() } }
  return (
    <>
      {until ? (
        <span className="admin-on">
          <span className="admin-pill" role="status" title={`Admin until ${clock(until)}`}>Admin<span className="sr-only"> is on until {clock(until)}</span></span>
          <button type="button" className="text-btn admin-off" onClick={off}>Turn off</button>
        </span>
      ) : (
        <button type="button" className="text-btn admin-link" onClick={() => { setError([]); setOpen(true) }}>I have the admin password</button>
      )}
      {createPortal(<Dialog open={open} title="Admin password" onClose={() => setOpen(false)} actions={<>
        <Button kind="quiet" onClick={() => setOpen(false)}>Cancel</Button>
        <Button busy={busy} disabled={!password} onClick={unlock}>Unlock</Button>
      </>}>
        <p>For your own recording: on this browser, for {health.admin.hours} hours, it lifts the {health.limits.live_episodes}-episode limit and the daily run counts.
          A run still stops at ${health.admin.run_cap_usd.toFixed(0)}, and admin spending at ${health.admin.daily_usd.toFixed(0)} a day.</p>
        {error.length > 0 && <Banner tone="problem" lines={error} />}
        <form onSubmit={(e) => { e.preventDefault(); if (password) void unlock() }}>
          <label className="field" htmlFor={id}><span>Admin password</span>
            <input id={id} className="input" type="password" autoComplete="off" value={password} onChange={(e) => setPassword(e.target.value)} /></label>
        </form>
      </Dialog>, document.body)}  {/* outside the top bar's header landmark */}
    </>
  )
}
