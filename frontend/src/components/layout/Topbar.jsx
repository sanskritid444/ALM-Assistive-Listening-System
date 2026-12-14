import { useEffect } from 'react'
import { useLocation } from 'react-router-dom'
import { CircleCheck, Loader } from 'lucide-react'
import { useBackend, LIVE_LABELS } from '../../context/BackendContext.jsx'
import { NAV_ITEMS } from './navItems.js'

export default function Topbar() {
  const { pathname } = useLocation()
  const be = useBackend()
  const page = NAV_ITEMS.find((n) => n.path === pathname) ?? NAV_ITEMS[0]
  useEffect(() => { document.title = `${page.label} – ALM` }, [page.label]) // tab title shows the current page
  return (
    <header className="topbar">
      <div>
        <h1 className="topbar__title">{page.label}</h1>
        <p className="topbar__sub">{page.subtitle}</p>
      </div>
      {be.status === 'online'
        ? <span className="pill pill--ok"><CircleCheck size={14} aria-hidden="true" /> Backend connected · {be.live.length ? be.live.map((k) => LIVE_LABELS[k].toLowerCase()).join(', ') : 'no live services available'}</span>
        : be.status === 'checking'
          ? <span className="pill pill--demo"><Loader size={14} aria-hidden="true" /> Checking backend…</span>
          : <span className="pill pill--demo">Backend disconnected</span>}
    </header>
  )
}
