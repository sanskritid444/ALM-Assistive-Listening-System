import { useEffect, useState } from 'react'

// Reads (never requests) the browser permission for 'microphone' or 'camera'.
// Returns a monitoring status. Nothing is "active" until a real stream is started in a later step.
export default function usePermission(name) {
  const [status, setStatus] = useState('available')
  useEffect(() => {
    if (!navigator.permissions?.query) return // unsupported (e.g. Firefox for some names): stay "available"
    let result
    const apply = () => setStatus(result.state === 'denied' ? 'denied' : 'available')
    navigator.permissions.query({ name }).then((r) => { result = r; apply(); r.onchange = apply }).catch(() => {})
    return () => { if (result) result.onchange = null }
  }, [name])
  return status
}
