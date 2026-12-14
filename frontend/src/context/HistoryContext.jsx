import { createContext, useCallback, useContext, useEffect, useMemo } from 'react'
import useLocalStorage from '../hooks/useLocalStorage.js'
import { useSettings } from './SettingsContext.jsx'

// One shared activity log for every page. Stored in this browser only.
// Privacy: only short text and metadata are saved. Raw audio and video are never stored.
// Entry: { id, time (ISO string), category: transcript|sound|sign|upload|emergency, title, detail }
const HistoryContext = createContext(null)
const MAX_ENTRIES = 500

export function HistoryProvider({ children }) {
  const [entries, setEntries] = useLocalStorage('alm.history', []) // newest first
  const { settings } = useSettings()
  // Automatic deletion of items older than the chosen number of days (0 = never).
  useEffect(() => {
    if (!settings.retentionDays) return
    const cutoff = Date.now() - settings.retentionDays * 864e5
    setEntries((l) => { const kept = l.filter((e) => new Date(e.time).getTime() >= cutoff); return kept.length === l.length ? l : kept })
  }, [settings.retentionDays, setEntries])
  const log = useCallback((category, title, detail = '', extra = {}) => {
    if (!settings.saveHistory) return // user chose not to save history
    setEntries((l) => [{ id: crypto.randomUUID(), time: new Date().toISOString(), category, title, detail, ...extra }, ...l].slice(0, MAX_ENTRIES))
  }, [setEntries, settings.saveHistory])
  const clear = useCallback(() => setEntries([]), [setEntries])
  const value = useMemo(() => ({ entries, log, clear }), [entries, log, clear])
  return <HistoryContext.Provider value={value}>{children}</HistoryContext.Provider>
}
export const useHistory = () => useContext(HistoryContext)
