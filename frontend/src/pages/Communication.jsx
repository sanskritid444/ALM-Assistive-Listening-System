import { useEffect, useRef, useState } from 'react'
import { Volume2, Pause, Play, Square, Upload, Copy, FileAudio, Loader, CircleAlert, MessageCircle } from 'lucide-react'
import { useSettings } from '../context/SettingsContext.jsx'
import { makeUtterance } from '../services/speech.js'
import SignOutput from '../components/SignOutput.jsx'
import { useHistory } from '../context/HistoryContext.jsx'
import { useToast } from '../components/ui/Toast.jsx'
import { analyzeAudio, processAudio, validateAudioFile, MAX_AUDIO_MB } from '../services/audioService.js'
import { useBackend } from '../context/BackendContext.jsx'

const canSpeak = 'speechSynthesis' in window

export default function Communication() {
  const toast = useToast()
  const backend = useBackend()
  const { log } = useHistory()
  // --- Text to speech (browser voice for now; backend route later: POST /api/tts/speak with eSpeak NG) ---
  const [text, setText] = useState('')
  const { settings, update } = useSettings()
  const rate = settings.speechRate
  const setRate = (v) => update('speechRate', v)
  const [speech, setSpeech] = useState('idle') // idle | speaking | paused
  function speak(t = text) {
    if (!t.trim()) return
    window.speechSynthesis.cancel()
    const u = makeUtterance(t, settings)
    u.onend = () => setSpeech('idle')
    u.onerror = () => setSpeech('idle')
    window.speechSynthesis.speak(u); setSpeech('speaking')
  }
  function pauseResume() {
    if (speech === 'speaking') { window.speechSynthesis.pause(); setSpeech('paused') }
    else { window.speechSynthesis.resume(); setSpeech('speaking') }
  }
  function stopSpeech() { window.speechSynthesis.cancel(); setSpeech('idle') }
  useEffect(() => () => { if (canSpeak) window.speechSynthesis.cancel() }, [])

  // --- Audio upload (WhatsApp voice notes and other audio files) ---
  const [file, setFile] = useState(null)
  const [audioUrl, setAudioUrl] = useState('')
  const [status, setStatus] = useState('idle') // idle | processing | done | error
  const [error, setError] = useState('')
  const [result, setResult] = useState(null)
  const [analysis, setAnalysis] = useState(null)
  const [analysisState, setAnalysisState] = useState('idle')
  const [analysisError, setAnalysisError] = useState('')
  const combinedFormatSupported = file && /\.(wav|flac|ogg|mp3)$/i.test(file.name)
  const alive = useRef(true)
  useEffect(() => { alive.current = true; return () => { alive.current = false } }, [])
  useEffect(() => () => { if (audioUrl) URL.revokeObjectURL(audioUrl) }, [audioUrl]) // free memory

  async function onPick(e) {
    const f = e.target.files[0]
    e.target.value = '' // lets the same file be picked again
    if (!f) return
    const problem = validateAudioFile(f)
    if (problem) { setError(problem); setStatus('error'); setFile(null); setAudioUrl(''); setResult(null); return }
    setFile(f); setAudioUrl(URL.createObjectURL(f)); setResult(null); setAnalysis(null); setAnalysisState('idle'); setAnalysisError(''); setError(''); setStatus('processing')
    try {
      const r = await processAudio(f)
      if (!alive.current) return
      setResult(r); setStatus('done'); log('upload', `Transcribed ${f.name}`, r.transcript); toast('Audio transcription finished.', 'success')
    } catch (err) {
      if (!alive.current) return
      console.error(err); setError(err.message || 'Processing failed. Try again, or use a different file.'); setStatus('error')
    }
  }
  async function runCombinedAnalysis() {
    if (!file) return
    setAnalysisState('processing'); setAnalysisError(''); setAnalysis(null)
    try {
      const r = await analyzeAudio(file)
      if (!alive.current) return
      setAnalysis(r); setAnalysisState('done')
      toast(r.status === 'success' ? 'Recording analysis finished.' : 'Recording analysis finished with unavailable stages.', r.status === 'success' ? 'success' : 'info')
    } catch (err) {
      if (!alive.current) return
      setAnalysisError(err.message || 'Combined analysis failed.'); setAnalysisState('error')
    }
  }
  async function copy(t) {
    try { await navigator.clipboard.writeText(t); toast('Copied.', 'success') } catch { toast('Could not copy. Select the text and copy it manually.', 'error') }
  }

  return (
    <div className="comm">
      <section className="card" aria-label="Text to speech">
        <h3>Type to speak</h3>
        <label className="form" style={{ minWidth: 0 }}>
          <span className="small muted">Write what you want to say. ALM reads it aloud.</span>
          <textarea className="textarea" rows={6} value={text} onChange={(e) => setText(e.target.value)} placeholder="Type your message here" />
        </label>
        <label className="form" style={{ minWidth: 0 }}>
          <span className="small">Speech speed: {rate.toFixed(1)}×</span>
          <input type="range" min="0.5" max="1.5" step="0.1" value={rate} onChange={(e) => setRate(+e.target.value)} />
        </label>
        {!canSpeak && <p className="form__error" role="alert">This browser cannot read text aloud. Try Chrome, Edge or Safari.</p>}
        <div className="row">
          <button className="btn" onClick={() => speak()} disabled={!canSpeak || !text.trim()}><Volume2 size={17} aria-hidden="true" />Speak</button>
          <button className="btn btn--ghost" onClick={pauseResume} disabled={speech === 'idle'}>{speech === 'paused' ? <Play size={17} aria-hidden="true" /> : <Pause size={17} aria-hidden="true" />}{speech === 'paused' ? 'Resume' : 'Pause'}</button>
          <button className="btn btn--ghost" onClick={stopSpeech} disabled={speech === 'idle'}><Square size={17} aria-hidden="true" />Stop</button>
        </div>
        <p className="note">Uses your browser’s built-in voice for now. Live speech-to-text from the microphone is on the Live Assist page.</p>
      </section>

      <section className="card" aria-label="Audio upload">
        <header className="card__head"><h3>Audio and voice notes</h3><span className={`pill ${backend.capabilities.audio_transcription ? 'pill--ok' : 'pill--demo'}`}>{backend.capabilities.audio_transcription ? 'Whisper ready' : backend.status === 'checking' ? 'Checking Whisper…' : 'Whisper unavailable'}</span></header>
        <ol className="steps small muted">
          <li>Save the WhatsApp voice note to your computer (WhatsApp Web or Desktop: open the message menu and choose Download).</li>
          <li>Upload it here.</li>
          <li>ALM turns it into text. ALM cannot read your WhatsApp account or chats.</li>
        </ol>
        <label className="btn btn--ghost upload"><Upload size={17} aria-hidden="true" />Choose audio file
          <input type="file" accept="audio/*,.opus,.ogg,.oga,.m4a,.amr" onChange={onPick} className="sr-only" />
        </label>
        <p className="small muted">Up to {MAX_AUDIO_MB} MB. The file is played in your browser and is not saved.</p>

        {status === 'error' && <p className="form__error" role="alert"><CircleAlert size={15} aria-hidden="true" /> {error}</p>}
        {file && status !== 'error' && (
          <div className="file">
            <div className="row"><FileAudio size={18} aria-hidden="true" /><strong className="file__name">{file.name}</strong>
              <span className={`badge ${status === 'done' ? 'badge--active' : 'badge--paused'}`}>{status === 'done' ? 'Done' : <><Loader size={13} aria-hidden="true" />Processing…</>}</span></div>
            <audio controls src={audioUrl} className="player" aria-label={`Play ${file.name}`} />
          </div>
        )}
        {!file && status !== 'error' && <div className="empty empty--inline"><MessageCircle size={22} aria-hidden="true" /><p>No file yet. Choose a voice note to see its text here.</p></div>}

        {status === 'done' && result && (
          <div className="result">
          <div className="card__head"><h3>Transcript</h3><span className="pill">From uploaded audio</span></div>
          <p className="result__text">{result.transcript}</p>
            <p className="small muted">{result.silent ? 'No speech detected in this recording.' : `Transcription took ${result.inference_seconds.toFixed(1)} seconds for ${result.audio_seconds.toFixed(1)} seconds of audio.`} Word-level timestamps are not available.</p>
            <div className="row">
              <button className="btn btn--ghost btn--sm" onClick={() => speak(result.transcript)} disabled={!canSpeak}><Volume2 size={15} aria-hidden="true" />Read aloud</button>
              <button className="btn btn--ghost btn--sm" onClick={() => copy(result.transcript)}><Copy size={15} aria-hidden="true" />Copy</button>
            </div>
            <h3 className="result__h">Sign output</h3>
            <SignOutput text={result.transcript} />
          </div>
        )}
        {status === 'done' && result && (
          <div className="result">
            <div className="card__head"><h3>Full recording analysis</h3><span className={`pill ${analysis?.status === 'success' ? 'pill--ok' : 'pill--demo'}`}>{analysis ? analysis.status.replace('_', ' ') : 'Optional'}</span></div>
            <p className="small muted">Run Member 1’s offline pipeline for speech activity, noise reduction, speaker separation, and environmental sound labels. Runs may take a while; unavailable model stages are reported in the result.</p>
            <button className="btn btn--ghost" onClick={runCombinedAnalysis} disabled={!combinedFormatSupported || !backend.capabilities.audio_transcription || analysisState === 'processing'}>
              {analysisState === 'processing' ? <><Loader size={16} aria-hidden="true" />Analyzing recording…</> : 'Analyze recording'}
            </button>
            {!combinedFormatSupported && <p className="small muted">Full analysis accepts WAV, FLAC, OGG, or MP3 files. Basic transcription still accepts other supported audio formats.</p>}
            {!backend.capabilities.audio_transcription && <p className="small muted">Whisper must be ready to analyze a recording.</p>}
            {analysisState === 'error' && <p className="form__error" role="alert"><CircleAlert size={15} aria-hidden="true" /> {analysisError}</p>}
            {analysis && <>
              <div className="row small" aria-label="Pipeline stage status">
                {Object.entries(analysis.summary?.stage_statuses || {}).map(([stage, stageStatus]) => <span className={`pill ${stageStatus === 'success' ? 'pill--ok' : 'pill--demo'}`} key={stage}>{stage.replaceAll('_', ' ')}: {stageStatus}</span>)}
              </div>
              {analysis.processing?.transcription?.status === 'success' && <><h4>Transcript</h4><p className="result__text">{analysis.processing.transcription.text || 'No speech detected.'}</p></>}
              {analysis.processing?.diarization?.status === 'success' && (() => {
                const diarization = analysis.processing.diarization
                const turns = diarization.segments || []
                const aligned = analysis.speech_segments_with_speakers
                return <details className="analysis-detail">
                  <summary>Speaker activity: {diarization.speaker_count ?? 0} speaker{diarization.speaker_count === 1 ? '' : 's'}, {diarization.segment_count ?? turns.length} turn{(diarization.segment_count ?? turns.length) === 1 ? '' : 's'}</summary>
                  {turns.length ? <ol className="timeline">
                    {turns.map((turn, i) => <li className="tl tl--info" key={`${turn.start}-${i}`}>
                      <time>{Number(turn.start).toFixed(2)}–{Number(turn.end).toFixed(2)}s</time>
                      <strong>{turn.speaker}</strong>
                      <span className="muted small">{Number(turn.duration).toFixed(2)} seconds</span>
                    </li>)}
                  </ol> : <p className="small muted">No speaker turns were found in this recording.</p>}
                  {aligned?.status === 'success' && <>
                    <p className="small muted">Approximate speaker matches for speech intervals. Whisper has no word timestamps, so speaker labels cannot be attached to individual words.</p>
                    <ol className="timeline">
                      {(aligned.segments || []).map((segment, i) => <li className="tl tl--info" key={`${segment.start}-${i}`}>
                        <time>{Number(segment.start).toFixed(2)}–{Number(segment.end).toFixed(2)}s</time>
                        <strong>{segment.primary_speaker || 'Speaker unassigned'}{segment.multiple_speakers ? ' · overlapping speakers' : ''}</strong>
                        <span className="muted small">{Number(segment.duration).toFixed(2)} seconds</span>
                      </li>)}
                    </ol>
                  </>}
                </details>
              })()}
              {analysis.processing?.vad?.status === 'success' && <details className="analysis-detail">
                <summary>Speech intervals: {analysis.processing.vad.speech_segment_count ?? 0}</summary>
                <ol className="timeline">
                  {(analysis.processing.vad.segments || []).map((segment, i) => <li className="tl tl--info" key={`${segment.start}-${i}`}>
                    <time>{Number(segment.start).toFixed(2)}–{Number(segment.end).toFixed(2)}s</time>
                    <strong>Speech</strong>
                    <span className="muted small">{Number(segment.duration).toFixed(2)} seconds</span>
                  </li>)}
                </ol>
              </details>}
              {analysis.summary?.top_environmental_sounds?.length > 0 && <p className="small">Top sound labels: {analysis.summary.top_environmental_sounds.map((x) => `${x.sound} (${Math.round(x.max_confidence * 100)}%)`).join(', ')}</p>}
              {analysis.warnings?.length > 0 && <ul className="small muted">{analysis.warnings.map((warning, i) => <li key={i}>{warning}</li>)}</ul>}
              {analysis.errors?.length > 0 && <details><summary>Stage details</summary><ul className="small muted">{analysis.errors.map((item, i) => <li key={i}>{item.stage}: {item.message}</li>)}</ul></details>}
            </>}
          </div>
        )}
      </section>
    </div>
  )
}
