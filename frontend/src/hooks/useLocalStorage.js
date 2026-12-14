import { useEffect, useState } from 'react'

// useState that survives reloads. Data stays in this browser only; storage errors never crash the app.
export default function useLocalStorage(key, initial) {
  const [value, setValue] = useState(() => {
    try { const raw = localStorage.getItem(key); return raw === null ? initial : JSON.parse(raw) } catch { return initial }
  })
  useEffect(() => { try { localStorage.setItem(key, JSON.stringify(value)) } catch (e) { console.error('Could not save', key, e) } }, [key, value])
  return [value, setValue]
}
