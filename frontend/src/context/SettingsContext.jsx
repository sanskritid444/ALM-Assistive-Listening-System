import { createContext, useCallback, useContext, useEffect, useMemo } from 'react'
import useLocalStorage from '../hooks/useLocalStorage.js'

// All user preferences in one place. Only changed values are stored, so new defaults reach existing users.
export const DEFAULTS = {
  fontSize: 'medium',      // small | medium | large | xlarge
  contrast: 'normal',      // normal | high
  motion: 'system',        // system | reduce
  captionSize: 'medium',   // small | medium | large | xlarge
  showConfidence: true,
  speechRate: 1, speechVolume: 1, voiceURI: '',
  micDeviceId: '', recognitionLanguage: 'en-IN', speechSensitivity: 'normal', soundSensitivity: 'medium',
  cameraDeviceId: '', showBestGuess: true,
  visualAlerts: true, criticalToasts: true,
  defaultContactId: '', speakQuickReplies: true, quickReplies: ['HELP', 'YES', 'NO', 'PLEASE'], autoEmergencyEmail: false,
  saveHistory: true, retentionDays: 0, // 0 = keep until cleared
}
const SettingsContext = createContext(null)

export function SettingsProvider({ children }) {
  const [stored, setStored] = useLocalStorage('alm.settings', {})
  const settings = useMemo(() => ({ ...DEFAULTS, ...stored }), [stored])
  const update = useCallback((key, value) => setStored((s) => ({ ...s, [key]: value })), [setStored])
  const reset = useCallback(() => setStored({}), [setStored])

  // Display settings are applied as attributes on <html>; styles react to them in global.css.
  useEffect(() => {
    const root = document.documentElement
    root.dataset.fontSize = settings.fontSize
    root.dataset.contrast = settings.contrast
    root.dataset.motion = settings.motion
    root.dataset.caption = settings.captionSize
  }, [settings.fontSize, settings.contrast, settings.motion, settings.captionSize])

  const value = useMemo(() => ({ settings, update, reset }), [settings, update, reset])
  return <SettingsContext.Provider value={value}>{children}</SettingsContext.Provider>
}
export const useSettings = () => useContext(SettingsContext)
