// DEMO ONLY: imitates the future environmental-sound pipeline (YAMNet -> alert manager -> /ws/session).
// It runs on its own timer and has no link to speech, matching the real design.
// Event shape: { type:'sound', id, time, category, severity, confidence }
export const SOUND_CATEGORIES = [
  { category: 'Fire alarm', severity: 'critical' }, { category: 'Glass breaking', severity: 'critical' },
  { category: 'Siren', severity: 'warning' }, { category: 'Vehicle horn', severity: 'warning' },
  { category: 'Doorbell', severity: 'info' }, { category: 'Knocking', severity: 'info' }, { category: 'Dog barking', severity: 'info' },
]
export function createMockMonitor({ onEvent }) {
  let timer, stopped = true
  const next = () => {
    timer = setTimeout(() => {
      if (stopped) return
      const c = SOUND_CATEGORIES[Math.floor(Math.random() * SOUND_CATEGORIES.length)]
      onEvent({ type: 'sound', id: crypto.randomUUID(), time: new Date().toLocaleTimeString([], { hour12: false }), ...c, confidence: +(0.5 + Math.random() * 0.45).toFixed(2) })
      next()
    }, 3000 + Math.random() * 3500)
  }
  return { start() { stopped = false; next() }, stop() { stopped = true; clearTimeout(timer) } }
}
