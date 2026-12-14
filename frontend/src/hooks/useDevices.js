import { useCallback, useEffect, useState } from 'react'

// Lists cameras ('videoinput') or microphones ('audioinput').
// Browsers hide device NAMES until permission has been granted once, so unlock() asks for it on request.
export default function useDevices(kind) {
  const [devices, setDevices] = useState([])
  const [error, setError] = useState('')
  const refresh = useCallback(async () => {
    try { setDevices((await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === kind)) }
    catch (e) { console.error(e); setError('Could not list devices.') }
  }, [kind])
  useEffect(() => {
    if (!navigator.mediaDevices?.enumerateDevices) { setError('This browser cannot list devices.'); return }
    refresh()
    navigator.mediaDevices.addEventListener('devicechange', refresh) // plugging a device in or out
    return () => navigator.mediaDevices.removeEventListener('devicechange', refresh)
  }, [refresh])
  const labelsHidden = devices.length > 0 && devices.every((d) => !d.label)
  async function unlock() {
    try {
      const s = await navigator.mediaDevices.getUserMedia(kind === 'audioinput' ? { audio: true } : { video: true })
      s.getTracks().forEach((t) => t.stop()) // only needed to reveal names; stop at once
      await refresh(); return ''
    } catch (e) { return e.name === 'NotAllowedError' ? 'Access was blocked, so device names stay hidden.' : 'Could not access the device.' }
  }
  return { devices, labelsHidden, error, unlock }
}
