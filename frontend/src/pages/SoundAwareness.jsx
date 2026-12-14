import { useEffect, useRef, useState } from 'react'
import { Play, Square, OctagonAlert, TriangleAlert, Info, BellOff, Check, Upload, Loader, CircleAlert } from 'lucide-react'
import useSoundMonitor from '../hooks/useSoundMonitor.js'
import StatusBadge from '../components/ui/StatusBadge.jsx'
import { useSettings } from '../context/SettingsContext.jsx'
import { SOUND_SENSITIVITY, analyzeSoundFile } from '../services/soundService.js'
import { useHistory } from '../context/HistoryContext.jsx'
import { useToast } from '../components/ui/Toast.jsx'
import useLocalStorage from '../hooks/useLocalStorage.js'
import { useBackend } from '../context/BackendContext.jsx'
import { sendEmergencyLocationEmail } from '../services/emergencyService.js'

// Severity always has an icon + word, so it never depends on colour.
const SEV = { info: ['Informational', Info], warning: ['Warning', TriangleAlert], critical: ['Critical', OctagonAlert] }
const pct = (c) => `${Math.round(c * 100)}%`
// YAMNet scores are treated as possible detections because predictions can be incorrect.
const wording = (e) => `Possible ${e.category.toLowerCase()}`

export default function SoundAwareness() {
  const toast = useToast()
  const { log } = useHistory()
  const { settings } = useSettings()
  const backend = useBackend()
  const [contacts] = useLocalStorage('alm.emergency.contacts', [])
  const [flashing, setFlashing] = useState(false)
  const [activeCriticalId, setActiveCriticalId] = useState(null)
  const [criticalDeadline, setCriticalDeadline] = useState(null)
  const [secondsLeft, setSecondsLeft] = useState(30)
  const [timedOut, setTimedOut] = useState(false)
  const audioContext = useRef(null)
  const alarmOscillator = useRef(null)
  const alarmGain = useRef(null)
  const alarmPulse = useRef(null)
  const escalationAttempted = useRef(null)
  const [escalationStatus, setEscalationStatus] = useState('')
  function stopAlarm() {
    clearInterval(alarmPulse.current)
    alarmPulse.current = null
    try { alarmOscillator.current?.stop() } catch {}
    alarmOscillator.current = null
    alarmGain.current = null
  }
  function startAlarm() {
    if (!audioContext.current || alarmOscillator.current) return
    const context = audioContext.current
    const oscillator = context.createOscillator()
    const gain = context.createGain()
    oscillator.type = 'square'
    oscillator.frequency.value = 880
    gain.gain.value = 0.0001
    oscillator.connect(gain); gain.connect(context.destination); oscillator.start()
    alarmOscillator.current = oscillator
    alarmGain.current = gain
    let on = false
    alarmPulse.current = setInterval(() => {
      on = !on
      gain.gain.setTargetAtTime(on ? 0.12 : 0.0001, context.currentTime, 0.025)
    }, 450)
    on = true; gain.gain.setTargetAtTime(0.12, context.currentTime, 0.025)
  }
  const flash = () => { setFlashing(true); setTimeout(() => setFlashing(false), 2500) } // screen-edge flash for critical sounds
  const { running, status, error: monitorError, events, start, stop, clear } = useSoundMonitor({
    deviceId: settings.micDeviceId,
    onEvent: (e) => log('sound', wording(e), `${SEV[e.severity][0]} · Model score ${pct(e.confidence)}`, { severity: e.severity, demo: false }),
    onCritical: (e) => { setActiveCriticalId((id) => id || e.id); setCriticalDeadline((deadline) => deadline || Date.now() + 30_000); setTimedOut(false); setEscalationStatus(''); if (settings.criticalToasts) toast(`${wording(e)} (${pct(e.confidence)})`, 'error'); if (settings.visualAlerts) flash() },
    minConfidence: SOUND_SENSITIVITY[settings.soundSensitivity],
  })
  const [tab, setTab] = useState('timeline') // timeline | history
  const [acked, setAcked] = useState(() => new Set())
  const [analysis, setAnalysis] = useState(null)
  const [analysisError, setAnalysisError] = useState('')
  const [analyzing, setAnalyzing] = useState(false)
  const pendingCritical = events.filter((e) => e.severity === 'critical' && !acked.has(e.id))
  const latestCritical = pendingCritical.find((e) => e.id === activeCriticalId) || pendingCritical[0]
  const shown = tab === 'timeline' ? events : events.filter((e) => e.severity !== 'info')

  useEffect(() => {
    if (!timedOut || !latestCritical || latestCritical.source !== 'live_microphone' ||
        !settings.autoEmergencyEmail || !backend.capabilities.emergency_email || escalationAttempted.current === latestCritical.id) return
    const contact = contacts.find((c) => c.id === settings.defaultContactId)
    if (!contact?.email) { setEscalationStatus('No email is saved for your default emergency contact.'); return }
    escalationAttempted.current = latestCritical.id
    setEscalationStatus('Getting your location…')
    const send = async () => {
      if (!navigator.geolocation) throw new Error('This browser does not provide location access.')
      const position = await new Promise((resolve, reject) => navigator.geolocation.getCurrentPosition(resolve, reject, { enableHighAccuracy: true, maximumAge: 0, timeout: 15_000 }))
      setEscalationStatus('Sending emergency email…')
      await sendEmergencyLocationEmail({
        recipient_email: contact.email,
        latitude: position.coords.latitude,
        longitude: position.coords.longitude,
        sound_label: wording(latestCritical),
        confidence: latestCritical.confidence,
        event_id: latestCritical.id,
      })
      setEscalationStatus(`Location email sent to ${contact.name}.`)
    }
    send().catch((error) => setEscalationStatus(error.message || 'Location email could not be sent.'))
  }, [timedOut, latestCritical?.id, settings.autoEmergencyEmail, settings.defaultContactId, backend.capabilities.emergency_email, contacts])

  useEffect(() => {
    if (!latestCritical) { stopAlarm(); setActiveCriticalId(null); setCriticalDeadline(null); setTimedOut(false); return }
    if (activeCriticalId !== latestCritical.id) {
      setActiveCriticalId(latestCritical.id); setCriticalDeadline(Date.now() + 30_000); setSecondsLeft(30); setTimedOut(false)
    }
  }, [latestCritical?.id])
  useEffect(() => {
    if (!latestCritical) return
    startAlarm()
    const tick = () => {
      const left = Math.max(0, Math.ceil((criticalDeadline - Date.now()) / 1000))
      setSecondsLeft(left)
      if (left === 0) setTimedOut(true)
    }
    tick()
    const timer = setInterval(tick, 200)
    return () => clearInterval(timer)
  }, [latestCritical?.id, criticalDeadline])
  useEffect(() => () => { stopAlarm(); audioContext.current?.close().catch(() => {}) }, [])

  function acknowledgeCritical(id) {
    setAcked((s) => new Set(s).add(id))
    stopAlarm()
    setActiveCriticalId(null); setCriticalDeadline(null); setTimedOut(false)
  }
  function startMonitoring() {
    const AudioContextClass = window.AudioContext || window.webkitAudioContext
    if (AudioContextClass && !audioContext.current) audioContext.current = new AudioContextClass()
    audioContext.current?.resume().catch(() => {})
    start()
    toast('Starting live microphone analysis with YAMNet.', 'info')
  }

  async function onChooseRecording(event) {
    const file = event.target.files?.[0]
    event.target.value = ''
    if (!file) return
    setAnalysis(null); setAnalysisError(''); setAnalyzing(true)
    try {
      setAnalysis(await analyzeSoundFile(file))
    } catch (error) {
      setAnalysisError(error.message || 'Sound analysis failed.')
    } finally {
      setAnalyzing(false)
    }
  }

  return (
    <div className="stack">
      {flashing && <div className="flash" aria-hidden="true" />}
      {latestCritical && (
        <div className="crit" role="alert">
          <OctagonAlert size={28} aria-hidden="true" />
          <div><strong>Critical sound: {wording(latestCritical)}</strong><p>Detected at {latestCritical.time} · Model score {pct(latestCritical.confidence)}. Check your surroundings.</p><p className="crit__timer" role="timer">{timedOut ? 'Not acknowledged in 30 seconds.' : `Acknowledge within ${secondsLeft} seconds.`}</p></div>
          <button className="btn btn--ghost" onClick={() => acknowledgeCritical(latestCritical.id)}><Check size={16} aria-hidden="true" />Acknowledge</button>
        </div>
      )}

      {timedOut && latestCritical && <div className="notice" role="alert"><strong>Emergency check needed</strong><p>This is a model prediction, not confirmation of danger. Check your surroundings and use the Emergency page if you need help.</p>{escalationStatus && <p role="status">{escalationStatus}</p>}</div>}

      <section className="card sound__bar" aria-label="Monitoring controls">
        <div className="row">
          <StatusBadge status={running ? 'active' : 'available'} />
          <span className="pill pill--demo">{backend.capabilities.sound ? 'YAMNet · microphone analysis' : 'YAMNet unavailable'}</span>
        </div>
        <div className="row">
          <button className="btn" onClick={startMonitoring} disabled={running || !backend.capabilities.sound}><Play size={17} aria-hidden="true" />Start monitoring</button>
          <button className="btn btn--ghost" onClick={() => { stop(); toast('Monitoring stopped.', 'success') }} disabled={!running}><Square size={17} aria-hidden="true" />Stop monitoring</button>
        </div>
        {!backend.capabilities.sound && <p className="small muted">Live sound analysis needs TensorFlow and TensorFlow Hub installed in the backend, plus access to download YAMNet.</p>}
        {monitorError && <p className="form__error" role="alert">{monitorError}</p>}
        {status === 'connecting' && <p className="small muted" role="status">Starting microphone and loading YAMNet. The first model load may take a while.</p>}
        <p className="note">YAMNet analyzes microphone audio independently from speech. Each three-second chunk is sent to the local backend; the first result may be delayed while the model loads. Sound predictions can be incorrect, miss sounds, or raise false alerts. Use other safety measures too.</p>
      </section>

      <section className="card" aria-label="Analyze a saved recording">
        <header className="card__head"><h3>Analyze a saved recording</h3><span className="pill pill--demo">YAMNet analysis</span></header>
        <p className="small muted">Upload a WAV, FLAC, OGG, or MP3 file up to 25 MB and 10 minutes. The model returns sound-class scores to help review the recording. Live monitoring analyzes microphone chunks independently from speech.</p>
        <label className="btn btn--ghost upload"><Upload size={17} aria-hidden="true" />{analyzing ? 'Analyzing…' : 'Choose audio file'}
          <input type="file" accept="audio/wav,audio/flac,audio/ogg,audio/mpeg,.wav,.flac,.ogg,.mp3" onChange={onChooseRecording} className="sr-only" disabled={analyzing} />
        </label>
        {analyzing && <p className="small muted" role="status"><Loader size={14} aria-hidden="true" /> Loading YAMNet and analyzing the recording… The first run may download the model.</p>}
        {analysisError && <p className="form__error" role="alert"><CircleAlert size={15} aria-hidden="true" /> {analysisError}</p>}
        {analysis && (
          <>
            <p className="small muted">{analysis.audio_file} · {analysis.duration_seconds}s · {analysis.total_sound_classes} classes. Showing up to 30 of {analysis.total_segments} overlapping model windows.</p>
            <ol className="timeline">
              {analysis.segments.slice(0, 30).map((segment, index) => {
                const top = segment.predictions[0]
                if (!top) return null
                return <li key={`${segment.start_seconds}-${index}`} className="tl tl--info"><time>{segment.start_seconds.toFixed(2)}s</time><strong>Possible {top.sound.toLowerCase()}</strong><span className="muted small">Raw model score {pct(top.confidence)}</span></li>
              })}
            </ol>
            <p className="note">Sound scores can be incorrect, miss sounds, or show false detections. Don’t rely on these results as your only safety warning.</p>
          </>
        )}
      </section>

      <section className="card" aria-label="Detected sounds">
        <header className="card__head">
          <div className="tabs" role="group" aria-label="View">
            <button aria-pressed={tab === 'timeline'} onClick={() => setTab('timeline')}>Timeline</button>
            <button aria-pressed={tab === 'history'} onClick={() => setTab('history')}>Alert history</button>
          </div>
          <button className="btn btn--ghost btn--sm" onClick={() => { clear(); setAcked(new Set()); stopAlarm(); setActiveCriticalId(null); setCriticalDeadline(null); setTimedOut(false) }} disabled={!events.length || !!latestCritical}>Clear list</button>
        </header>
        {shown.length === 0 ? (
          <div className="empty empty--inline"><BellOff size={22} aria-hidden="true" />
            <p>{tab === 'history' && events.length ? 'No warnings or critical alerts yet.' : running ? 'Listening for sounds…' : 'No sounds yet. Start monitoring to see detections here.'}</p></div>
        ) : (
          <ol className="timeline">
            {shown.map((e) => {
              const [label, Icon] = SEV[e.severity]
              return (
                <li key={e.id} className={`tl tl--${e.severity}`}>
                  <time>{e.time}</time>
                  <strong>{wording(e)}</strong>
                  <span className="tl__sev"><Icon size={14} aria-hidden="true" />{label}</span>
                  <span className="muted small">Model score {pct(e.confidence)}</span>
                </li>
              )
            })}
          </ol>
        )}
      </section>
    </div>
  )
}
