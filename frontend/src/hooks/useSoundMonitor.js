import { useCallback, useRef, useState } from 'react'
import useLiveSession from './useLiveSession.js'
import { analyzeSoundChunk, soundEventsFromAnalysis } from '../services/soundService.js'

export default function useSoundMonitor({ onCritical, onEvent, minConfidence = 0, deviceId = '' } = {}) {
  const [events, setEvents] = useState([])
  const criticalRef = useRef(onCritical)
  const eventRef = useRef(onEvent)
  const minRef = useRef(minConfidence)
  const lastEventAt = useRef(new Map())
  criticalRef.current = onCritical
  eventRef.current = onEvent
  minRef.current = minConfidence

  const analyzeChunk = useCallback(async (blob) => {
    const result = await analyzeSoundChunk(blob)
    const now = Date.now()
    const detections = soundEventsFromAnalysis(result, minRef.current).filter((event) => {
      const previous = lastEventAt.current.get(event.category) || 0
      const cooldown = event.severity === 'critical' ? 30_000 : 12_000
      if (now - previous < cooldown) return false
      lastEventAt.current.set(event.category, now)
      return true
    })
    for (const event of detections) {
      setEvents((current) => [event, ...current].slice(0, 200))
      eventRef.current?.(event)
      if (event.severity === 'critical') criticalRef.current?.(event)
    }
  }, [])

  const session = useLiveSession({ transcribe: false, onChunk: analyzeChunk, deviceId, chunkSeconds: 3 })
  const running = session.status === 'connecting' || session.status === 'connected'
  const clear = useCallback(() => { setEvents([]); lastEventAt.current.clear() }, [])

  return { running, status: session.status, error: session.error, events, start: session.start, stop: session.stop, clear }
}
