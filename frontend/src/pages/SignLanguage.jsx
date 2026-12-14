import { useEffect, useRef, useState } from 'react'
import { Camera, CameraOff, VideoOff, HelpCircle, ShieldAlert } from 'lucide-react'
import { Link } from 'react-router-dom'
import useCamera from '../hooks/useCamera.js'
import StatusBadge from '../components/ui/StatusBadge.jsx'
import { useSettings } from '../context/SettingsContext.jsx'
import { useHistory } from '../context/HistoryContext.jsx'
import { useToast } from '../components/ui/Toast.jsx'
import { ISL_SIGN_LABELS } from '../data/islVocabulary.js'
import { createRecognizer, CONFIDENCE_THRESHOLD } from '../services/signService.js'

const pct = (c) => Math.round(c * 100)

export default function SignLanguage() {
  const toast = useToast()
  const { settings } = useSettings()
  const cam = useCamera(settings.cameraDeviceId)
  const { log } = useHistory()
  const [history, setHistory] = useState([]) // newest first
  const [recognitionError, setRecognitionError] = useState('')
  const [recognitionReady, setRecognitionReady] = useState(false)
  const recognizer = useRef(null)
  const logRef = useRef(log)
  logRef.current = log // latest log() even if History settings change while running
  const active = cam.status === 'active'
  const latest = history[0]
  const uncertain = latest && latest.confidence < CONFIDENCE_THRESHOLD

  // Recognition only runs while the camera is on; camera frames are sent to the local backend in short windows.
  useEffect(() => {
    if (!active) return
    setRecognitionError('')
    setRecognitionReady(false)
    recognizer.current = createRecognizer({
      video: cam.videoRef.current,
      onPrediction: (p) => {
        setRecognitionReady(true)
        setHistory((h) => [p, ...h].slice(0, 30))
        logRef.current('sign', p.confidence < CONFIDENCE_THRESHOLD ? 'Uncertain sign' : p.label, `Confidence ${pct(p.confidence)}%${p.confidence < CONFIDENCE_THRESHOLD ? ` · best guess: ${p.label}` : ''}`)
      },
      onError: (error) => setRecognitionError(error.message || 'Sign recognition failed.'),
    })
    recognizer.current.start()
    return () => recognizer.current?.stop()
  }, [active, cam.videoRef])

  const camBadge = { idle: 'available', requesting: 'paused', active: 'active', denied: 'denied', error: 'error' }[cam.status]

  return (
    <div className="sign">
      <section className="card" aria-label="Camera">
        <div className="camera">
          <video ref={cam.videoRef} autoPlay playsInline muted aria-label="Camera preview" className={active ? '' : 'camera__off'} />
          {!active && (
            <div className="camera__placeholder">
              {cam.status === 'denied' ? <ShieldAlert size={30} aria-hidden="true" /> : <VideoOff size={30} aria-hidden="true" />}
              <p>{cam.status === 'requesting' ? 'Waiting for camera permission…' : cam.message || 'Camera is off. Nothing is being recorded.'}</p>
            </div>
          )}
        </div>
        <div className="sound__bar">
          <div className="row"><StatusBadge status={camBadge} /><span className="small muted">{cam.status === 'requesting' && 'Check your browser’s permission prompt'}</span></div>
          <div className="row">
            <button className="btn" onClick={cam.start} disabled={active || cam.status === 'requesting'}><Camera size={17} aria-hidden="true" />Start camera</button>
            <button className="btn btn--ghost" onClick={() => { cam.stop(); toast('Camera stopped.', 'success') }} disabled={!active}><CameraOff size={17} aria-hidden="true" />Stop camera</button>
          </div>
        </div>
        <p className="note">Camera frames are sent to the local backend for recognition and are not stored. Stop the camera to stop frame processing.</p>
      </section>

      <div className="stack">
        <section className="card" aria-label="Prediction">
          <header className="card__head"><h3>Recognition</h3><span className={`pill ${recognitionError ? 'pill--demo' : ''}`}>{recognitionError ? 'Backend unavailable' : recognitionReady ? 'Live model' : active ? 'Connecting to model' : 'Camera off'}</span></header>
          <p className="small muted">Status: {recognitionError || (active ? 'Sampling camera frames for sign recognition.' : 'Not running. Start the camera first.')}</p>
          {!latest ? <p className="predict predict--none">No prediction yet</p> : uncertain ? (
            <div><p className="predict predict--uncertain"><HelpCircle size={22} aria-hidden="true" />Uncertain</p><p className="small muted">Confidence {pct(latest.confidence)}% is below the {pct(CONFIDENCE_THRESHOLD)}% threshold. Try signing again, slowly and in view.</p></div>
          ) : (
            <div><p className="predict">{latest.label}</p><p className="small muted">Confidence {pct(latest.confidence)}%</p></div>
          )}
          {latest && (
            <div className="meter" role="img" aria-label={`Confidence ${pct(latest.confidence)} percent, threshold ${pct(CONFIDENCE_THRESHOLD)} percent`}>
              <div className="meter__fill" style={{ width: `${pct(latest.confidence)}%` }} />
              <div className="meter__mark" style={{ left: `${pct(CONFIDENCE_THRESHOLD)}%` }} />
            </div>
          )}
        </section>

        <section className="card" aria-label="Recognition history">
          <h3>History</h3>
          {history.length === 0 ? <p className="muted small">Predictions will be listed here.</p> : (
            <ol className="list hist">
              {history.map((p) => (
                <li key={p.id} className="line">
                  <strong>{p.confidence < CONFIDENCE_THRESHOLD ? 'Uncertain' : p.label}</strong>
                  <span className="muted small">{new Date(p.timestamp).toLocaleTimeString([], { hour12: false })} · {pct(p.confidence)}%{settings.showBestGuess && p.confidence < CONFIDENCE_THRESHOLD && ` · best guess: ${p.label}`}</span>
                </li>
              ))}
            </ol>
          )}
        </section>

        <section className="card" aria-label="Supported vocabulary">
          <h3>What this can recognise</h3>
          <p className="small muted">Camera recognition checks each window with both the 55-class hand/pose model and the 12-class Holistic model, covering {ISL_SIGN_LABELS.length} signs one at a time. To look up more signs, use the ISL dictionary search in text-to-sign output or open the full dictionary.</p>
          <details className="vocab"><summary>Show all {ISL_SIGN_LABELS.length} signs</summary><div className="chips">{ISL_SIGN_LABELS.map((l) => <span key={l} className="chip chip--plain">{l}</span>)}</div></details>
          <a className="link" href="https://islrtc.nic.in/isl-dictionary/" target="_blank" rel="noreferrer">Open the official ISLRTC dictionary</a>
          <Link to="/emergency" className="link">Use quick replies for those</Link>
        </section>
      </div>
    </div>
  )
}
