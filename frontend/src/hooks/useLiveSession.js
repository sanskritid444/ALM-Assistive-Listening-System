import { useCallback, useEffect, useRef, useState } from 'react'
import { processAudio } from '../services/audioService.js'

const DEFAULT_CHUNK_SECONDS = 5

function encodeWav(floatSamples, sampleRate) {
  const bytesPerSample = 2
  const buffer = new ArrayBuffer(44 + floatSamples.length * bytesPerSample)
  const view = new DataView(buffer)
  const write = (offset, value) => [...value].forEach((char, i) => view.setUint8(offset + i, char.charCodeAt(0)))
  write(0, 'RIFF'); view.setUint32(4, 36 + floatSamples.length * bytesPerSample, true)
  write(8, 'WAVE'); write(12, 'fmt '); view.setUint32(16, 16, true)
  view.setUint16(20, 1, true); view.setUint16(22, 1, true)
  view.setUint32(24, sampleRate, true); view.setUint32(28, sampleRate * bytesPerSample, true)
  view.setUint16(32, bytesPerSample, true); view.setUint16(34, 16, true)
  write(36, 'data'); view.setUint32(40, floatSamples.length * bytesPerSample, true)
  let offset = 44
  for (const sample of floatSamples) {
    const clipped = Math.max(-1, Math.min(1, sample))
    view.setInt16(offset, clipped < 0 ? clipped * 0x8000 : clipped * 0x7fff, true)
    offset += bytesPerSample
  }
  return new Blob([buffer], { type: 'audio/wav' })
}

export default function useLiveSession({ onEntry, onChunk, onSessionStart, onSessionStop, onPoll, onPipelineEvents, speakerMode = 'auto', speakerLabels = false, transcribe = true, deviceId = '', chunkSeconds = DEFAULT_CHUNK_SECONDS, speechSensitivity = 'normal', autoGainControl = false, noiseSuppression = true } = {}) {
  const [status, setStatus] = useState('disconnected') // disconnected | connecting | connected | error
  const [error, setError] = useState('')
  const [entries, setEntries] = useState([])
  const capture = useRef(null)
  const queue = useRef([])
  const processing = useRef(false)
  const active = useRef(false)
  const onEntryRef = useRef(onEntry)
  const onChunkRef = useRef(onChunk)
  const onSessionStartRef = useRef(onSessionStart)
  const onSessionStopRef = useRef(onSessionStop)
  const onPollRef = useRef(onPoll)
  const onPipelineEventsRef = useRef(onPipelineEvents)
  const sessionId = useRef(null)
  const sessionClosing = useRef(false)
  onEntryRef.current = onEntry
  onChunkRef.current = onChunk
  onSessionStartRef.current = onSessionStart
  onSessionStopRef.current = onSessionStop
  onPollRef.current = onPoll
  onPipelineEventsRef.current = onPipelineEvents

  const drainQueue = useCallback(async () => {
    if (processing.current) return
    processing.current = true
    try {
      while (queue.current.length) {
        const blob = queue.current.shift()
        const chunkResult = await onChunkRef.current?.(blob)
        if (chunkResult?.events?.length) onPipelineEventsRef.current?.(chunkResult.events)
        if (!transcribe) continue
        const file = new File([blob], `live-audio-${Date.now()}.wav`, { type: 'audio/wav' })
        const result = await processAudio(file, { speechSensitivity })
        const text = result.transcript?.trim()
        if (text) {
          const event = {
            type: 'transcript', id: crypto.randomUUID(), time: new Date().toLocaleTimeString([], { hour12: false }),
            speaker: 'Speaker unknown', text, source: 'local_whisper',
          }
          setEntries((current) => [...current, event])
          onEntryRef.current?.(event)
        }
      }
    } catch (err) {
      queue.current = []
      active.current = false
      sessionClosing.current = Boolean(sessionId.current)
      const message = err.message || 'Live transcription failed.'
      setError(message)
      setStatus('error')
      const current = capture.current
      capture.current = null
      if (current) {
        current.processor.onaudioprocess = null
        current.processor.disconnect(); current.source.disconnect(); current.silent.disconnect()
        current.stream.getTracks().forEach((track) => track.stop())
        current.context.close().catch(() => {})
      }
    } finally {
      processing.current = false
      if (!active.current && !queue.current.length && sessionClosing.current && sessionId.current) {
        const id = sessionId.current
        sessionClosing.current = false
        try {
          const result = await onSessionStopRef.current?.(id)
          if (result?.events?.length) onPipelineEventsRef.current?.(result.events)
        } catch (err) {
          setError(err.message || 'Could not finish speaker diarization.')
        } finally {
          sessionId.current = null
        }
      }
    }
  }, [speechSensitivity, transcribe])

  const stop = useCallback(() => {
    active.current = false
    if (sessionId.current) sessionClosing.current = true
    const current = capture.current
    capture.current = null
    if (current) {
      if (current.sampleCount >= current.sampleRate * 0.5) {
        const samples = new Float32Array(current.sampleCount)
        let offset = 0
        current.parts.forEach((part) => { samples.set(part, offset); offset += part.length })
        queue.current.push(encodeWav(samples, current.sampleRate))
      }
      current.processor.onaudioprocess = null
      current.processor.disconnect(); current.source.disconnect(); current.silent.disconnect()
      current.stream.getTracks().forEach((track) => track.stop())
      current.context.close().catch(() => {})
    }
    setStatus('disconnected')
    drainQueue()
  }, [drainQueue])

  const start = useCallback(async () => {
    if (active.current) return
    setError('')
    setStatus('connecting')
    if (!navigator.mediaDevices?.getUserMedia) {
      setError('This browser cannot access a microphone. Try Chrome, Edge, or Safari over localhost.')
      setStatus('error')
      return
    }
    let acquiredStream, acquiredContext
    try {
      if (onSessionStartRef.current) {
        const result = await onSessionStartRef.current(speechSensitivity, speakerMode, speakerLabels)
        sessionId.current = result.session_id
        if (result.events?.length) onPipelineEventsRef.current?.(result.events)
      }
      const stream = acquiredStream = await navigator.mediaDevices.getUserMedia({
        audio: { ...(deviceId ? { deviceId: { exact: deviceId } } : {}), channelCount: 1, echoCancellation: true, noiseSuppression, autoGainControl },
      })
      const AudioContextClass = window.AudioContext || window.webkitAudioContext
      if (!AudioContextClass) throw new Error('This browser does not support microphone audio processing.')
      const context = acquiredContext = new AudioContextClass()
      await context.resume()
      const source = context.createMediaStreamSource(stream)
      const processor = context.createScriptProcessor(4096, 1, 1)
      const silent = context.createGain()
      silent.gain.value = 0
      const state = { stream, context, source, processor, silent, sampleRate: context.sampleRate, parts: [], sampleCount: 0 }
      capture.current = state
      active.current = true
      processor.onaudioprocess = (event) => {
        if (!active.current || capture.current !== state) return
        state.parts.push(new Float32Array(event.inputBuffer.getChannelData(0)))
        state.sampleCount += event.inputBuffer.length
        if (state.sampleCount >= state.sampleRate * chunkSeconds) {
          const samples = new Float32Array(state.sampleCount)
          let offset = 0
          state.parts.forEach((part) => { samples.set(part, offset); offset += part.length })
          queue.current.push(encodeWav(samples, state.sampleRate))
          state.parts = []; state.sampleCount = 0
          if (queue.current.length > 4) {
            setError('Transcription is falling behind. Stop listening, then try again when the backend is ready.')
            stop()
            setStatus('error')
            return
          }
          drainQueue()
        }
      }
      source.connect(processor); processor.connect(silent); silent.connect(context.destination)
      setStatus('connected')
    } catch (err) {
      if (sessionId.current) {
        Promise.resolve(onSessionStopRef.current?.(sessionId.current)).catch(() => {})
        sessionId.current = null
      }
      const current = capture.current
      capture.current = null
      active.current = false
      if (current) {
        current.processor.disconnect(); current.source.disconnect(); current.silent.disconnect()
        current.stream.getTracks().forEach((track) => track.stop())
        current.context.close().catch(() => {})
      } else {
        acquiredStream?.getTracks().forEach((track) => track.stop())
        acquiredContext?.close().catch(() => {})
      }
      setError(err.name === 'NotAllowedError' ? 'Microphone access was denied. Allow it in the browser address bar and try again.' : err.message || 'Could not start microphone capture.')
      setStatus('error')
    }
  }, [autoGainControl, chunkSeconds, deviceId, drainQueue, noiseSuppression, speakerLabels, speakerMode, speechSensitivity, stop])

  useEffect(() => {
    if (!onPoll) return undefined
    const timer = window.setInterval(async () => {
      if (!active.current || !sessionId.current || processing.current) return
      try {
        const result = await onPollRef.current?.(sessionId.current)
        if (result?.events?.length) onPipelineEventsRef.current?.(result.events)
      } catch (err) {
        if (active.current) {
          setError(err.message || 'Live diarization connection was lost.')
          setStatus('error')
        }
      }
    }, 900)
    return () => window.clearInterval(timer)
  }, [onPoll])

  useEffect(() => {
    if (status === 'disconnected' && sessionId.current) {
      sessionClosing.current = true
      if (!processing.current && !queue.current.length) drainQueue()
    }
  }, [status, drainQueue])

  const clear = useCallback(() => setEntries([]), [])
  useEffect(() => () => {
    active.current = false
    const current = capture.current
    capture.current = null
    if (current) {
      current.processor.onaudioprocess = null
      current.processor.disconnect(); current.source.disconnect(); current.silent.disconnect()
      current.stream.getTracks().forEach((track) => track.stop())
      current.context.close().catch(() => {})
    }
    queue.current = []
    if (sessionId.current) Promise.resolve(onSessionStopRef.current?.(sessionId.current)).catch(() => {})
    sessionId.current = null
  }, [])

  return { status, error, entries, start, stop, clear }
}
