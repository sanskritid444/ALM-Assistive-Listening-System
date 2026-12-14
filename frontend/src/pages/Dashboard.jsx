import { Link } from 'react-router-dom'
import { Mic, Camera, Ear, AudioLines, Hand, MessagesSquare, Siren, Info, ChevronRight, MessageSquareOff, BellOff } from 'lucide-react'
import StatusBadge from '../components/ui/StatusBadge.jsx'
import usePermission from '../hooks/usePermission.js'
import { useHistory } from '../context/HistoryContext.jsx'

const SEVERITY = { info: 'Informational', warning: 'Warning', critical: 'Critical' }
const timeOf = (iso) => new Date(iso).toLocaleTimeString([], { hour12: false })

function DeviceCard({ icon: Icon, title, status, note }) {
  return (
    <article className="card device">
      <div className="device__head"><span className="icon-chip"><Icon size={18} aria-hidden="true" /></span><StatusBadge status={status} /></div>
      <h3>{title}</h3>
      <p className="muted">{note}</p>
    </article>
  )
}

export default function Dashboard() {
  const mic = usePermission('microphone')
  const cam = usePermission('camera')
  const { entries } = useHistory()
  // Everything below comes from the shared activity log, so it always matches the Activity History page.
  const transcripts = entries.filter((e) => e.category === 'transcript').slice(0, 3)
  const sounds = entries.filter((e) => e.category === 'sound').slice(0, 3)
  const today = entries.filter((e) => new Date(e.time).toDateString() === new Date().toDateString())
  const count = (c) => today.filter((e) => e.category === c).length
  const summary = [['Transcript lines', count('transcript')], ['Sound events', count('sound')], ['Signs recognised', count('sign')], ['Audio files processed', count('upload')]]
  const noteFor = (s, idle) => (s === 'denied' ? 'Blocked in browser settings. Allow access to use this.' : idle)

  return (
    <div className="stack">
      <section className="welcome">
        <div>
          <h2>Welcome to ALM</h2>
          <p>Captions, sound alerts and sign recognition in one place. Nothing listens or watches until you start it.</p>
        </div>
        <Link to="/emergency" className="btn btn--critical"><Siren size={18} aria-hidden="true" />Emergency</Link>
      </section>

      <section aria-label="System status" className="grid grid--3">
        <DeviceCard icon={Mic} title="Microphone" status={mic} note={noteFor(mic, 'Ready. Starts when you press Start listening.')} />
        <DeviceCard icon={Camera} title="Camera" status={cam} note={noteFor(cam, 'Ready. Starts when you open Sign Language.')} />
        <DeviceCard icon={Ear} title="Environmental monitoring" status="available" note="Runs on its own, even when nobody is speaking." />
      </section>

      <section className="grid grid--bento">
        <article className="card">
          <header className="card__head"><h3>Recent transcription</h3></header>
          {transcripts.length === 0 ? (
            <div className="empty empty--inline"><MessageSquareOff size={22} aria-hidden="true" /><p>No transcript lines yet.</p></div>
          ) : (
            <ul className="list">
              {transcripts.map((t) => (
                <li key={t.id} className="line"><span className="line__meta"><time dateTime={t.time}>{timeOf(t.time)}</time></span><span>{t.title}</span><span className="muted small">{t.detail}</span></li>
              ))}
            </ul>
          )}
          <Link to="/live-assist" className="link">Open Live Assist <ChevronRight size={15} aria-hidden="true" /></Link>
        </article>

        <article className="card">
          <header className="card__head"><h3>Recent sound alerts</h3></header>
          {sounds.length === 0 ? (
            <div className="empty empty--inline"><BellOff size={22} aria-hidden="true" /><p>No sounds detected yet.</p></div>
          ) : (
            <ul className="list">
              {sounds.map((a) => (
                <li key={a.id} className={`alert alert--${a.severity ?? 'info'}`}>
                  <span className="alert__sev">{SEVERITY[a.severity ?? 'info']}</span><strong>{a.title}</strong>
                  <span className="muted small">{timeOf(a.time)} · {a.detail.split(' · ').pop()}</span>
                </li>
              ))}
            </ul>
          )}
          <p className="muted small"><Info size={13} aria-hidden="true" /> Review each detection against the sound you hear.</p>
        </article>

        <article className="card">
          <header className="card__head"><h3>Quick actions</h3></header>
          <div className="actions">
            <Link to="/live-assist" className="btn"><AudioLines size={17} aria-hidden="true" />Start live captions</Link>
            <Link to="/sign-language" className="btn btn--ghost"><Hand size={17} aria-hidden="true" />Recognise signs</Link>
            <Link to="/communication" className="btn btn--ghost"><MessagesSquare size={17} aria-hidden="true" />Type to speak</Link>
          </div>
        </article>

        <article className="card">
          <header className="card__head"><h3>Today’s activity</h3></header>
          <dl className="stats">{summary.map(([label, value]) => (<div key={label}><dd>{value}</dd><dt>{label}</dt></div>))}</dl>
        </article>
      </section>
    </div>
  )
}
