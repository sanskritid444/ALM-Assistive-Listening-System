import { createContext, useContext, useEffect, useMemo, useState } from 'react'

// Tracks whether the FastAPI backend is reachable and which features it says really work (GET /health),
// plus whether the real-time channel (/ws/session) connects. When the backend is off, the app stays in demo mode.
const BackendContext = createContext(null)
export const LIVE_LABELS = { sign_predict: 'Sign recognition', text_to_sign: 'Text to sign mapping', audio: 'Live speech recognition', audio_transcription: 'Audio upload transcription', sound: 'Sound detection', emergency_email: 'Emergency email delivery', tts: 'Text to speech' }
const CHECK_EVERY_MS = 8000

export function BackendProvider({ children }) {
  const [health, setHealth] = useState({ status: 'checking', version: '', capabilities: {}, reasons: {} })
  const [ws, setWs] = useState('closed') // closed | connected

  // 1. Poll /health (paused while the tab is hidden).
  useEffect(() => {
    let stop = false
    async function check() {
      const ctrl = new AbortController()
      const timer = setTimeout(() => ctrl.abort(), 3000)
      try {
        const r = await fetch('/health', { signal: ctrl.signal })
        if (!r.ok) throw new Error(`HTTP ${r.status}`)
        const j = await r.json()
        if (!stop) setHealth({ status: 'online', version: j.version, capabilities: j.capabilities ?? {}, reasons: j.unavailable_reasons ?? {} })
      } catch {
        if (!stop) setHealth({ status: 'offline', version: '', capabilities: {}, reasons: {} })
      } finally { clearTimeout(timer) }
    }
    check()
    const id = setInterval(() => { if (!document.hidden) check() }, CHECK_EVERY_MS)
    return () => { stop = true; clearInterval(id) }
  }, [])

  // 2. While the backend is online, hold one /ws/session connection open. Real events arrive on it in Phase 7.
  useEffect(() => {
    if (health.status !== 'online') { setWs('closed'); return }
    const url = `${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws/session`
    const sock = new WebSocket(url)
    sock.onmessage = (e) => { try { if (JSON.parse(e.data).type === 'ready') setWs('connected') } catch (err) { console.error('Bad WebSocket message', err) } }
    sock.onclose = () => setWs('closed')
    return () => { sock.onclose = null; sock.close() }
  }, [health.status])

  const value = useMemo(() => {
    const live = Object.keys(LIVE_LABELS).filter((k) => health.capabilities[k])
    return { ...health, ws, live }
  }, [health, ws])
  return <BackendContext.Provider value={value}>{children}</BackendContext.Provider>
}
export const useBackend = () => useContext(BackendContext)
