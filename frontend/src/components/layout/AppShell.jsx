import { useEffect, useRef } from 'react'
import { Outlet, useLocation } from 'react-router-dom'
import Sidebar from './Sidebar.jsx'
import Topbar from './Topbar.jsx'

export default function AppShell() {
  const { pathname } = useLocation()
  const mainRef = useRef(null)
  const first = useRef(true)
  // After navigating, move focus to the page content so keyboard and screen-reader users start at the top.
  useEffect(() => { if (first.current) { first.current = false; return } mainRef.current?.focus({ preventScroll: true }); window.scrollTo(0, 0) }, [pathname])
  return (
    <div className="shell">
      <a className="skip-link" href="#main">Skip to main content</a>
      <Sidebar />
      <div className="shell__body">
        <Topbar />
        <main id="main" ref={mainRef} className="shell__main" tabIndex={-1}><Outlet /></main>
      </div>
    </div>
  )
}
