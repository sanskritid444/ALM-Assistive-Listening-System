export async function analyzeSoundFile(file) {
  const body = new FormData()
  body.append('file', file, file.name)
  const response = await fetch('/api/sound/analyze', { method: 'POST', body })
  const result = await response.json().catch(() => ({}))
  if (!response.ok) throw new Error(result?.error?.message || `Sound analysis failed (HTTP ${response.status}).`)
  return result
}

export async function analyzeSoundChunk(blob) {
  const file = new File([blob], `live-sound-${Date.now()}.wav`, { type: 'audio/wav' })
  return analyzeSoundFile(file)
}

function classifyAlert(label) {
  const name = label.toLowerCase()
  if (/fire alarm|smoke detector|smoke alarm|civil defense siren|siren/.test(name)) return { category: label, severity: 'critical' }
  if (/glass/.test(name) && /break|shatter/.test(name)) return { category: label, severity: 'critical' }
  if (/vehicle horn|car horn|truck horn|air horn|honking/.test(name)) return { category: label, severity: 'warning' }
  if (/alarm/.test(name)) return { category: label, severity: 'warning' }
  if (/doorbell|door bell|knock|dog bark|barking/.test(name)) return { category: label, severity: 'info' }
  return null
}

// YAMNet scores are estimates. Return only mapped sound classes and preserve
// the source so downstream UI can distinguish live detections from demo events.
export function soundEventsFromAnalysis(result, minConfidence = 0) {
  const strongest = new Map()
  for (const segment of result?.segments || []) {
    for (const prediction of [...(segment.predictions || []), ...(segment.diagnostic_predictions || [])]) {
      const classification = classifyAlert(String(prediction.sound || ''))
      const confidence = Number(prediction.confidence)
      if (!classification || !Number.isFinite(confidence) || confidence < minConfidence) continue
      const previous = strongest.get(classification.category)
      if (!previous || confidence > previous.confidence) strongest.set(classification.category, { ...classification, confidence })
    }
  }
  const time = new Date().toLocaleTimeString([], { hour12: false })
  return [...strongest.values()].map((event) => ({
    type: 'sound', id: crypto.randomUUID(), time, source: 'live_microphone', ...event,
  }))
}

// Detections below this confidence are ignored. Higher sensitivity = more detections, more false alarms.
export const SOUND_SENSITIVITY = { low: 0.75, medium: 0.6, high: 0.5 }
