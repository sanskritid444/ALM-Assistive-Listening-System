import { useCallback, useEffect, useRef, useState } from 'react'
import { Play, Square, Trash2, Volume2, Wifi, WifiOff, Loader, Mic, MessageSquareOff } from 'lucide-react'
import useLiveSession from '../hooks/useLiveSession.js'
import usePermission from '../hooks/usePermission.js'
import StatusBadge from '../components/ui/StatusBadge.jsx'
import ConfirmDialog from '../components/ui/ConfirmDialog.jsx'
import { useHistory } from '../context/HistoryContext.jsx'
import { useSettings } from '../context/SettingsContext.jsx'
import { makeUtterance } from '../services/speech.js'
import { useToast } from '../components/ui/Toast.jsx'
import SignOutput from '../components/SignOutput.jsx'
import { useBackend } from '../context/BackendContext.jsx'
import { getLiveDiarizationEvents, sendLiveDiarizationChunk, startLiveDiarization, stopLiveDiarization } from '../services/audioService.js'

// Speaker identity = text label + shape marker + colour (never colour alone).
const SPEAKER_STYLES = { 'Speaker 1': ['var(--teal-ink)', '●'], 'Speaker 2': ['var(--blue)', '■'], 'Speaker 3': ['#8A5BD6', '▲'] }
const CONN = { disconnected: ['Stopped', WifiOff], connecting: ['Starting recognition…', Loader], connected: ['Listening · local Whisper', Wifi], error: ['Needs attention', WifiOff] }

export default function LiveAssist() {
  const { log } = useHistory()
  const { settings } = useSettings()
  const backend = useBackend()
  const [transcriptEntries, setTranscriptEntries] = useState([])
  const [speakerMode, setSpeakerMode] = useState('auto')
  const [speakerLabels, setSpeakerLabels] = useState(false)
  const applyPipelineEvents = useCallback((events) => {
    for (const event of events) {
      if (event.event_type === 'transcript') {
        const speakerStatus = speakerLabels ? event.speaker_status || 'pending' : 'disabled'
        const entry = {
          id: String(event.segment_id), segmentId: String(event.segment_id),
          time: new Date().toLocaleTimeString([], { hour12: false }),
          speaker: speakerStatus === 'assigned' ? event.speaker_label : speakerStatus === 'overlap' ? 'Overlapping speakers' : speakerStatus === 'unknown' ? 'Speaker unknown' : speakerStatus === 'disabled' ? 'Speaker labels off' : 'Speaker pending',
          speakerStatus, text: event.text, source: 'live_diarization',
        }
        setTranscriptEntries((current) => {
          const index = current.findIndex((item) => item.segmentId === entry.segmentId)
          if (index < 0) return [...current, entry]
          const next = [...current]; next[index] = { ...next[index], ...entry }; return next
        })
        if (event.status === 'final') log('transcript', `${entry.speaker}: ${event.text}`, speakerLabels ? 'Live Whisper transcript with delayed anonymous speaker diarization.' : 'Live Whisper transcript; speaker labels were disabled to reduce CPU use.', { demo: false })
      } else if (event.event_type === 'speaker_assignment') {
        const speakerStatus = event.speaker_status || 'unknown'
        const speaker = speakerStatus === 'assigned' ? event.speaker_label : speakerStatus === 'overlap' ? 'Overlapping speakers' : 'Speaker unknown'
        setTranscriptEntries((current) => current.map((item) => item.segmentId === String(event.segment_id) ? { ...item, speaker, speakerStatus } : item))
      }
    }
  }, [log, speakerLabels])
  const handleChunk = useCallback((blob) => sendLiveDiarizationChunk(sessionRef.current, blob), [])
  const handleStartSession = useCallback(async (sensitivity, mode, labels) => {
    const result = await startLiveDiarization(sensitivity, mode, labels)
    sessionRef.current = result.session_id
    return result
  }, [])
  const handleStopSession = useCallback(async (id) => {
    const result = await stopLiveDiarization(id)
    sessionRef.current = null
    return result
  }, [])
  const handlePoll = useCallback((id) => getLiveDiarizationEvents(id), [])
  const sessionRef = useRef(null)
  const { status, error, start, stop, clear } = useLiveSession({
    chunkSeconds: 3,
    transcribe: false,
    onChunk: handleChunk,
    onSessionStart: handleStartSession,
    onSessionStop: handleStopSession,
    onPoll: handlePoll,
    onPipelineEvents: applyPipelineEvents,
    speakerMode,
    speakerLabels,
    deviceId: settings.micDeviceId,
    speechSensitivity: settings.speechSensitivity,
    autoGainControl: settings.speechSensitivity === 'high',
    noiseSuppression: settings.speechSensitivity !== 'high',
  })
  const mic = usePermission('microphone')
  const toast = useToast()
  const [confirmClear, setConfirmClear] = useState(false)
  const endRef = useRef(null)
  const running = status === 'connecting' || status === 'connected'
  const last = transcriptEntries[transcriptEntries.length - 1]
  const [connLabel, ConnIcon] = CONN[status]

  useEffect(() => { endRef.current?.scrollIntoView({ block: 'nearest' }) }, [transcriptEntries.length])

  // Browser speech synthesis for now; the planned backend path is eSpeak NG via POST /api/tts/speak.
  function speak(text) {
    if (!('speechSynthesis' in window)) return toast('This browser cannot read text aloud.', 'error')
    window.speechSynthesis.cancel()
    window.speechSynthesis.speak(makeUtterance(text, settings))
  }
  return (
    <div className="live">
      <section className="card live__controls" aria-label="Controls">
        <h3>Listening</h3>
        <button className="btn" onClick={start} disabled={running || !backend.capabilities.audio_transcription}><Play size={17} aria-hidden="true" />Start listening</button>
        <button className="btn btn--ghost" onClick={() => { stop(); toast('Session stopped.', 'success') }} disabled={!running}><Square size={17} aria-hidden="true" />Stop listening</button>
        <dl className="kv">
          <div><dt>Recognition</dt><dd><span className={`badge ${status === 'connected' ? 'badge--active' : 'badge--available'}`}><ConnIcon size={13} aria-hidden="true" />{connLabel}</span></dd></div>
          <div><dt>Microphone</dt><dd><StatusBadge status={mic} /></dd></div>
        </dl>
        <label className="small muted" style={{ display: 'flex', alignItems: 'center', gap: 8, marginTop: 12 }}>
          <input type="checkbox" checked={speakerLabels} onChange={(event) => setSpeakerLabels(event.target.checked)} disabled={running} />
          Add speaker labels (uses more CPU)
        </label>
        {speakerLabels && <><label className="small muted" htmlFor="live-speaker-mode">Speaker mode</label>
          <select id="live-speaker-mode" className="select" value={speakerMode} onChange={(event) => setSpeakerMode(event.target.value)} disabled={running}>
            <option value="auto">Automatic · separate voices</option>
            <option value="one">One speaker · solo speech</option>
          </select></>}
        <p className="note"><Mic size={14} aria-hidden="true" /> Microphone audio is sent in three-second WAV chunks to the local ALM backend. Whisper transcribes speech{speakerLabels ? ' while speaker diarization runs in the background and updates anonymous voice labels' : ''}. Raw chunks are temporary and are not saved.</p>
        {speakerLabels && <p className="small muted">Speaker labels identify distinct voice clusters in this session, not people’s names. They can take time to update. Confidence scores are not currently provided by the live transcription model.</p>}
        {!speakerLabels && <p className="small muted">Fast mode leaves speaker labeling off to keep CPU use low. Turn on speaker labels when you need them.</p>}
        <p className="small muted">Transcripts are automatic and can still contain errors. Check uncertain words against what you heard.</p>
        {!backend.capabilities.audio_transcription && <p className="small muted">Live transcription needs Whisper available in the backend.</p>}
        {error && <p className="form__error" role="alert">{error}</p>}
      </section>

      <section className="card live__transcript" aria-label="Live transcript">
        <header className="card__head">
          <h3>Live transcript</h3>
          <div className="row">
            <span className={`pill ${backend.capabilities.audio_transcription ? 'pill--ok' : 'pill--demo'}`}>{backend.capabilities.audio_transcription ? speakerLabels ? 'Whisper + speaker labels' : 'Whisper · fast mode' : 'Whisper unavailable'}</span>
            <button className="btn btn--ghost btn--sm" onClick={() => { clear(); setTranscriptEntries([]) }} disabled={!transcriptEntries.length}><Trash2 size={15} aria-hidden="true" />Clear</button>
          </div>
        </header>
        {transcriptEntries.length === 0 ? (
          <div className="empty empty--inline"><MessageSquareOff size={22} aria-hidden="true" /><p>{running ? 'Waiting for the first transcription chunk…' : 'No transcript yet. Start listening to capture speech from your microphone.'}</p></div>
        ) : (
          <ol className="transcript" aria-live="polite">
            {transcriptEntries.map((e) => {
              const [color, mark] = SPEAKER_STYLES[e.speaker] ?? ['var(--text-2)', '◆']
              return (
                <li key={e.id} className="entry" style={{ '--sp': color }}>
                  <span className="entry__who"><span aria-hidden="true">{mark}</span>{e.speaker}</span>
                  <p>{e.text}</p>
                  <span className="entry__meta"><time>{e.time}</time>{settings.showConfidence && ' · Confidence unavailable'} · {e.speakerStatus === 'disabled' ? 'Speaker labels off' : e.speakerStatus === 'pending' ? 'Speaker assignment pending' : e.speakerStatus === 'overlap' ? 'Multiple speakers' : e.speakerStatus === 'unknown' ? 'Speaker not identified' : 'Anonymous voice label'}</span>
                  <button className="icon-btn" onClick={() => speak(e.text)} aria-label={`Read aloud: ${e.text}`}><Volume2 size={16} aria-hidden="true" /></button>
                </li>
              )
            })}
            <div ref={endRef} />
          </ol>
        )}
      </section>

      <section className="card live__isl" aria-label="Speech to sign output">
        <header className="card__head"><h3>Sign output</h3></header>
        <SignOutput text={last?.text} />
      </section>

      <ConfirmDialog open={confirmClear} title="Clear this transcript?" body="The lines on screen will be removed. This cannot be undone." confirmLabel="Clear transcript" danger
        onCancel={() => setConfirmClear(false)} onConfirm={() => { clear(); setTranscriptEntries([]); setConfirmClear(false); toast('Transcript cleared.', 'success') }} />
    </div>
  )
}
