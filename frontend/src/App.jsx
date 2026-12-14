import { Routes, Route, Navigate } from 'react-router-dom'
import AppShell from './components/layout/AppShell.jsx'
import Dashboard from './pages/Dashboard.jsx'
import LiveAssist from './pages/LiveAssist.jsx'
import SoundAwareness from './pages/SoundAwareness.jsx'
import SignLanguage from './pages/SignLanguage.jsx'
import Emergency from './pages/Emergency.jsx'
import Communication from './pages/Communication.jsx'
import ActivityHistory from './pages/ActivityHistory.jsx'
import Settings from './pages/Settings.jsx'
import NextStep from './pages/NextStep.jsx'
import { NAV_ITEMS } from './components/layout/navItems.js'

export default function App() {
  return (
    <Routes>
      <Route element={<AppShell />}>
        <Route index element={<Dashboard />} />
        <Route path="/live-assist" element={<LiveAssist />} />
        <Route path="/sound-awareness" element={<SoundAwareness />} />
        <Route path="/sign-language" element={<SignLanguage />} />
        <Route path="/emergency" element={<Emergency />} />
        <Route path="/communication" element={<Communication />} />
        <Route path="/history" element={<ActivityHistory />} />
        <Route path="/settings" element={<Settings />} />
        {/* Every other page is routed now so navigation is real; each is built in a later step. */}
        {NAV_ITEMS.filter((n) => !['/', '/live-assist', '/sound-awareness', '/sign-language', '/emergency', '/communication', '/history', '/settings'].includes(n.path)).map((n) => (
          <Route key={n.path} path={n.path} element={<NextStep item={n} />} />
        ))}
        <Route path="*" element={<Navigate to="/" replace />} />
      </Route>
    </Routes>
  )
}
