import { useMemo, useState } from 'react'
import { Search, Trash2, AudioLines, Ear, Hand, FileAudio, Siren, History as HistoryIcon, SearchX, Info } from 'lucide-react'
import { useHistory } from '../context/HistoryContext.jsx'
import ConfirmDialog from '../components/ui/ConfirmDialog.jsx'
import { useToast } from '../components/ui/Toast.jsx'

const CATEGORIES = {
  transcript: ['Transcriptions', AudioLines], sound: ['Sounds', Ear], sign: ['Signs', Hand],
  upload: ['Uploads', FileAudio], emergency: ['Emergency', Siren],
}
function dayLabel(iso) {
  const d = new Date(iso), today = new Date(), yest = new Date(); yest.setDate(today.getDate() - 1)
  if (d.toDateString() === today.toDateString()) return 'Today'
  if (d.toDateString() === yest.toDateString()) return 'Yesterday'
  return d.toLocaleDateString([], { weekday: 'long', day: 'numeric', month: 'long' })
}

export default function ActivityHistory() {
  const { entries, clear } = useHistory()
  const toast = useToast()
  const [query, setQuery] = useState('')
  const [category, setCategory] = useState('all')
  const [confirm, setConfirm] = useState(false)

  const shown = useMemo(() => {
    const q = query.trim().toLowerCase()
    return entries.filter((e) => (category === 'all' || e.category === category) && (!q || `${e.title} ${e.detail}`.toLowerCase().includes(q)))
  }, [entries, query, category])
  // Group by day, keeping the newest-first order.
  const groups = useMemo(() => {
    const out = []
    for (const e of shown) {
      const label = dayLabel(e.time)
      if (out.at(-1)?.label === label) out.at(-1).items.push(e); else out.push({ label, items: [e] })
    }
    return out
  }, [shown])

  return (
    <div className="stack">
      <section className="card" aria-label="Search and filter">
        <div className="hist__tools">
          <label className="search"><Search size={17} aria-hidden="true" /><span className="sr-only">Search activity</span>
            <input type="search" value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Search activity" /></label>
          <button className="btn btn--ghost" onClick={() => setConfirm(true)} disabled={!entries.length}><Trash2 size={16} aria-hidden="true" />Clear history</button>
        </div>
        <div className="tabs tabs--wrap" role="group" aria-label="Filter by type">
          <button aria-pressed={category === 'all'} onClick={() => setCategory('all')}>All</button>
          {Object.entries(CATEGORIES).map(([key, [label]]) => (
            <button key={key} aria-pressed={category === key} onClick={() => setCategory(key)}>{label}</button>
          ))}
        </div>
        <p className="note"><Info size={14} aria-hidden="true" /> Saved only in this browser (latest 500 items). Raw audio and video are never saved.</p>
      </section>

      {entries.length === 0 ? (
        <div className="empty"><div className="empty__icon"><HistoryIcon size={22} aria-hidden="true" /></div><h2>No activity yet</h2><p>Transcripts, sounds, signs, uploads and emergency actions appear here once you use ALM.</p></div>
      ) : shown.length === 0 ? (
        <div className="empty"><div className="empty__icon"><SearchX size={22} aria-hidden="true" /></div><h2>No matches</h2><p>Nothing matches “{query}” in this filter. Try a different word or choose All.</p></div>
      ) : (
        <section aria-label="Activity timeline" className="card">
          <p className="small muted" aria-live="polite">Showing {shown.length} of {entries.length}</p>
          {groups.map((g) => (
            <div key={g.label}>
              <h3 className="day">{g.label}</h3>
              <ol className="list">
                {g.items.map((e) => {
                  const [label, Icon] = CATEGORIES[e.category] ?? ['Other', HistoryIcon]
                  return (
                    <li key={e.id} className="ev">
                      <span className="icon-chip"><Icon size={16} aria-hidden="true" /></span>
                      <div className="ev__body">
                        <strong>{e.title}</strong>
                        {e.detail && <p className="muted small">{e.detail}</p>}
                        <p className="muted small">{label} · <time dateTime={e.time}>{new Date(e.time).toLocaleTimeString([], { hour12: false })}</time></p>
                      </div>
                    </li>
                  )
                })}
              </ol>
            </div>
          ))}
        </section>
      )}

      <ConfirmDialog open={confirm} title="Clear all activity history?" body="Every saved item will be deleted from this browser. This cannot be undone." confirmLabel="Clear history" danger
        onCancel={() => setConfirm(false)} onConfirm={() => { clear(); setConfirm(false); toast('History cleared.', 'success') }} />
    </div>
  )
}
