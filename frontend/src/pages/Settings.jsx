import { useState } from 'react'
import { Accessibility, Volume2, ShieldCheck, SlidersHorizontal, Mic, Camera, Siren, CameraOff } from 'lucide-react'
import { useSettings } from '../context/SettingsContext.jsx'
import { useHistory } from '../context/HistoryContext.jsx'
import { SettingRow, Segmented, Switch } from '../components/ui/SettingRow.jsx'
import ConfirmDialog from '../components/ui/ConfirmDialog.jsx'
import StatusBadge from '../components/ui/StatusBadge.jsx'
import usePermission from '../hooks/usePermission.js'
import useDevices from '../hooks/useDevices.js'
import useCamera from '../hooks/useCamera.js'
import useLocalStorage from '../hooks/useLocalStorage.js'
import { SOUND_SENSITIVITY } from '../services/soundService.js'
import { useBackend, LIVE_LABELS } from '../context/BackendContext.jsx'
import useVoices from '../hooks/useVoices.js'
import { makeUtterance } from '../services/speech.js'
import { useToast } from '../components/ui/Toast.jsx'

const SIZES = [['small', 'Small'], ['medium', 'Medium'], ['large', 'Large'], ['xlarge', 'Extra large']]

function AccessibilityPanel({ s, set }) {
  return (
    <>
      <SettingRow label="Text size" hint="Scales the whole app."><Segmented label="Text size" value={s.fontSize} options={SIZES} onChange={(v) => set('fontSize', v)} /></SettingRow>
      <SettingRow label="High contrast" hint="Darker text and stronger borders."><Segmented label="Contrast" value={s.contrast} options={[['normal', 'Standard'], ['high', 'High']]} onChange={(v) => set('contrast', v)} /></SettingRow>
      <SettingRow label="Reduce motion" hint="Standard follows your computer’s setting."><Segmented label="Motion" value={s.motion} options={[['system', 'Standard'], ['reduce', 'Reduced']]} onChange={(v) => set('motion', v)} /></SettingRow>
      <SettingRow label="Caption text size" hint="Size of the live transcript text."><Segmented label="Caption size" value={s.captionSize} options={SIZES} onChange={(v) => set('captionSize', v)} /></SettingRow>
      <SettingRow label="Show confidence in captions" hint="Low-confidence warnings always stay visible."><Switch label="Show confidence in captions" checked={s.showConfidence} onChange={(v) => set('showConfidence', v)} /></SettingRow>
      <SettingRow label="Flash screen for critical sounds" hint="A bright border around the screen, so you notice without sound."><Switch label="Flash screen for critical sounds" checked={s.visualAlerts} onChange={(v) => set('visualAlerts', v)} /></SettingRow>
      <SettingRow label="Pop-up for critical sounds" hint="A message that stays for a few seconds."><Switch label="Pop-up for critical sounds" checked={s.criticalToasts} onChange={(v) => set('criticalToasts', v)} /></SettingRow>
    </>
  )
}

function CommunicationPanel({ s, set }) {
  const voices = useVoices()
  const supported = 'speechSynthesis' in window
  function test() {
    window.speechSynthesis.cancel()
    window.speechSynthesis.speak(makeUtterance('This is how ALM will sound.', s))
  }
  if (!supported) return <p className="form__error" role="alert">This browser cannot read text aloud, so there are no voice settings. Try Chrome, Edge or Safari.</p>
  return (
    <>
      <SettingRow label="Voice" hint="Voices come from your browser and computer.">
        <select className="select" aria-label="Voice" value={s.voiceURI} onChange={(e) => set('voiceURI', e.target.value)}>
          <option value="">Browser default</option>
          {voices.map((v) => <option key={v.voiceURI} value={v.voiceURI}>{v.name} ({v.lang})</option>)}
        </select>
      </SettingRow>
      <SettingRow label={`Speech speed: ${s.speechRate.toFixed(1)}×`}><input type="range" aria-label="Speech speed" min="0.5" max="1.5" step="0.1" value={s.speechRate} onChange={(e) => set('speechRate', +e.target.value)} /></SettingRow>
      <SettingRow label={`Volume: ${Math.round(s.speechVolume * 100)}%`} hint="Also limited by your computer’s volume."><input type="range" aria-label="Speech volume" min="0.1" max="1" step="0.1" value={s.speechVolume} onChange={(e) => set('speechVolume', +e.target.value)} /></SettingRow>
      <SettingRow label="Try it"><button className="btn btn--ghost btn--sm" onClick={test}><Volume2 size={15} aria-hidden="true" />Play test tone</button></SettingRow>
    </>
  )
}


// Device list with names. Browsers hide names until permission is granted once.
function DeviceSelect({ kind, label, value, onChange }) {
  const { devices, labelsHidden, error, unlock } = useDevices(kind)
  const toast = useToast()
  if (error) return <span className="small muted">{error}</span>
  return (
    <div className="stack" style={{ gap: 8, alignItems: 'flex-end' }}>
      <select className="select" aria-label={label} value={value} onChange={(e) => onChange(e.target.value)}>
        <option value="">System default</option>
        {devices.map((d, i) => <option key={d.deviceId || i} value={d.deviceId}>{d.label || `Device ${i + 1}`}</option>)}
      </select>
      {labelsHidden && <button className="btn btn--ghost btn--sm" onClick={async () => { const m = await unlock(); if (m) toast(m, 'error') }}>Show device names</button>}
    </div>
  )
}

function AudioPanel({ s, set }) {
  const mic = usePermission('microphone')
  return (
    <>
      <SettingRow label="Microphone" hint="Used only while you start listening on the Live Assist page."><DeviceSelect kind="audioinput" label="Microphone" value={s.micDeviceId} onChange={(v) => set('micDeviceId', v)} /></SettingRow>
      <SettingRow label="Microphone permission" hint="Change it with the icon at the left of your browser’s address bar."><StatusBadge status={mic} /></SettingRow>
      <SettingRow label="Speech language" hint="Live Whisper transcription currently supports English only; this selection does not change the model language yet.">
        <select className="select" aria-label="Speech language" value={s.recognitionLanguage} onChange={(e) => set('recognitionLanguage', e.target.value)}>
          <option value="en-IN">English (India)</option><option value="en-US">English (US)</option><option value="hi-IN">Hindi</option>
        </select>
      </SettingRow>
      <SettingRow label="Voice detection sensitivity" hint="High uses browser microphone gain and a lower VAD threshold to catch quieter speech. It may also pass more background noise to Whisper.">
        <Segmented label="Voice detection sensitivity" value={s.speechSensitivity} options={[["low", "Low"], ["normal", "Normal"], ["high", "High"]]} onChange={(v) => set('speechSensitivity', v)} />
      </SettingRow>
      <SettingRow label="Sound alert sensitivity" hint={`Ignores predictions below a ${Math.round(SOUND_SENSITIVITY[s.soundSensitivity] * 100)}% YAMNet score. Higher sensitivity may show more detections.`}>
        <Segmented label="Sound alert sensitivity" value={s.soundSensitivity} options={[['low', 'Low'], ['medium', 'Medium'], ['high', 'High']]} onChange={(v) => set('soundSensitivity', v)} />
      </SettingRow>
    </>
  )
}

function CameraPanel({ s, set }) {
  const cam = useCamera(s.cameraDeviceId)
  const cperm = usePermission('camera')
  const on = cam.status === 'active'
  return (
    <>
      <SettingRow label="Camera" hint="Used by the Sign Language page."><DeviceSelect kind="videoinput" label="Camera" value={s.cameraDeviceId} onChange={(v) => { cam.stop(); set('cameraDeviceId', v) }} /></SettingRow>
      <SettingRow label="Camera permission"><StatusBadge status={cperm} /></SettingRow>
      <SettingRow label="Preview" hint="Switches the camera on only while you test it. Nothing is recorded.">
        {on ? <button className="btn btn--ghost btn--sm" onClick={cam.stop}><CameraOff size={15} aria-hidden="true" />Stop preview</button>
            : <button className="btn btn--ghost btn--sm" onClick={cam.start} disabled={cam.status === 'requesting'}><Camera size={15} aria-hidden="true" />Start preview</button>}
      </SettingRow>
      <div className="camera camera--small"><video ref={cam.videoRef} autoPlay playsInline muted aria-label="Camera preview" className={on ? '' : 'camera__off'} />
        {!on && <div className="camera__placeholder"><p>{cam.message || 'Preview is off.'}</p></div>}</div>
      <SettingRow label="Show best guess when unsure" hint="In the Sign Language history. The 60% confidence threshold comes from the model and can’t be changed here."><Switch label="Show best guess when unsure" checked={s.showBestGuess} onChange={(v) => set('showBestGuess', v)} /></SettingRow>
    </>
  )
}

function EmergencyPanel({ s, set }) {
  const [contacts] = useLocalStorage('alm.emergency.contacts', [])
  const be = useBackend()
  const defaultContact = contacts.find((c) => c.id === s.defaultContactId)
  const canEmail = Boolean(be.capabilities.emergency_email && be.capabilities.sound && defaultContact?.email)
  const QUICK = ['HELP', 'YES', 'NO', 'PLEASE']
  const toggle = (q) => set('quickReplies', s.quickReplies.includes(q) ? s.quickReplies.filter((x) => x !== q) : [...s.quickReplies, q])
  return (
    <>
      <SettingRow label="Default contact" hint={contacts.length ? 'Shown first on the Emergency page.' : 'Add a contact on the Emergency page first.'}>
        <select className="select" aria-label="Default contact" value={s.defaultContactId} onChange={(e) => set('defaultContactId', e.target.value)} disabled={!contacts.length}>
          <option value="">None</option>{contacts.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}
        </select>
      </SettingRow>
      <SettingRow label="Quick replies shown" hint="EMERGENCY is always shown.">
        <div className="row">{QUICK.map((q) => <label key={q} className="check"><input type="checkbox" checked={s.quickReplies.includes(q)} onChange={() => toggle(q)} />{q}</label>)}</div>
      </SettingRow>
      <SettingRow label="Read quick replies aloud"><Switch label="Read quick replies aloud" checked={s.speakQuickReplies} onChange={(v) => set('speakQuickReplies', v)} /></SettingRow>
      <SettingRow label="Confirm before calling" hint="Always on. ALM never starts a call without you confirming."><span className="badge badge--active">Always on</span></SettingRow>
      <SettingRow label="Automatic emergency location email" hint={canEmail ? 'After a critical YAMNet prediction remains unacknowledged for 30 seconds, ALM can email your default contact with your location. Model predictions can be incorrect.' : 'Requires a default contact with an email, configured Resend credentials, and YAMNet dependencies for live sound analysis.'}>
        <Switch label="Automatic emergency location email" checked={s.autoEmergencyEmail} disabled={!canEmail} onChange={(v) => set('autoEmergencyEmail', v)} />
      </SettingRow>
    </>
  )
}

function PrivacyPanel({ s, set }) {
  const { entries, clear } = useHistory()
  const toast = useToast()
  const mic = usePermission('microphone'), cam = usePermission('camera')
  const [confirm, setConfirm] = useState(false)
  return (
    <>
      <SettingRow label="Save activity history" hint="When off, new activity is not saved. Existing items stay until you clear them."><Switch label="Save activity history" checked={s.saveHistory} onChange={(v) => set('saveHistory', v)} /></SettingRow>
      <SettingRow label="Delete old history automatically">
        <Segmented label="Retention" value={s.retentionDays} options={[[0, 'Never'], [30, '30 days'], [7, '7 days']]} onChange={(v) => set('retentionDays', v)} />
      </SettingRow>
      <SettingRow label="Clear history" hint={`${entries.length} saved item${entries.length === 1 ? '' : 's'} in this browser.`}>
        <button className="btn btn--ghost btn--sm" onClick={() => setConfirm(true)} disabled={!entries.length}>Clear history</button>
      </SettingRow>
      <SettingRow label="Microphone permission" hint="Change it with the icon at the left of your browser’s address bar."><StatusBadge status={mic} /></SettingRow>
      <SettingRow label="Camera permission"><StatusBadge status={cam} /></SettingRow>
      <div className="notice">
        <strong>Privacy notes</strong>
        <ul>
          <li>ALM does not save raw audio or video recordings. Live audio is buffered temporarily only while listening is active.</li>
          <li>Settings, contacts and history stay in this browser only. Clearing your browser data removes them. If you opt in to automatic emergency emails, your location is sent to your selected contact through the configured email provider.</li>
          <li>When you upload an audio file, it is sent to the local ALM backend for transcription and its temporary copy is deleted after processing. When you start sign recognition, camera frames are sent to the local backend and are not stored.</li>
          <li>Live Assist and Sound Awareness send three-second microphone chunks to the local backend only while their monitoring is active. Sound predictions can be incorrect; raw chunks are temporary and not saved.</li>
          <li>Some browser voices (for example ones named “Google”) may send text to their provider to be spoken. Choose a local voice in Communication settings if that matters to you.</li>
        </ul>
      </div>
      <ConfirmDialog open={confirm} title="Clear all activity history?" body="Every saved item will be deleted from this browser. This cannot be undone." confirmLabel="Clear history" danger
        onCancel={() => setConfirm(false)} onConfirm={() => { clear(); setConfirm(false); toast('History cleared.', 'success') }} />
    </>
  )
}

function GeneralPanel({ reset }) {
  const toast = useToast()
  const be = useBackend()
  const [confirm, setConfirm] = useState(false)
  return (
    <>
      <SettingRow label="About ALM" hint="Assistive Listening and Communication System. A laptop web app for Deaf and hard-of-hearing people, including users of Indian Sign Language."><span className="small muted">Version 0.1</span></SettingRow>
      <SettingRow label="Backend" hint={be.status === 'online' ? `Version ${be.version}. Real-time channel: ${be.ws === 'connected' ? 'connected' : 'not connected'}.` : be.status === 'checking' ? 'Checking…' : 'Not reachable. In the backend folder run: python -m uvicorn app.main:app --port 8000'}>
        <span className={`badge ${be.status === 'online' ? 'badge--active' : 'badge--paused'}`}>{be.status === 'online' ? 'Online' : be.status === 'checking' ? 'Checking' : 'Offline'}</span>
      </SettingRow>
      {be.status === 'online' && (
        <div className="notice"><strong>What is live</strong>
          <ul>{Object.entries(LIVE_LABELS).map(([k, label]) => <li key={k}>{label}: {be.capabilities[k] ? 'Available' : 'Not available'}</li>)}</ul>
          {Object.values(be.reasons).map((r) => <p key={r} className="small muted">{r}</p>)}
        </div>
      )}
      <SettingRow label="Service status" hint={be.status === 'online' ? 'Features marked Available above are ready to use. Other features need their listed requirements.' : 'Start the backend to check which services are available.'}><span className={`pill ${be.status === 'online' ? 'pill--ok' : 'pill--demo'}`}>{be.status === 'online' ? be.live.length ? 'Services available' : 'No services available' : be.status === 'checking' ? 'Checking' : 'Backend disconnected'}</span></SettingRow>
      <SettingRow label="Reset all settings" hint="Returns every setting to its default. Contacts and history are not affected."><button className="btn btn--ghost btn--sm" onClick={() => setConfirm(true)}>Reset settings</button></SettingRow>
      <ConfirmDialog open={confirm} title="Reset all settings?" body="Text size, contrast, voice and privacy choices go back to their defaults." confirmLabel="Reset settings" danger
        onCancel={() => setConfirm(false)} onConfirm={() => { reset(); setConfirm(false); toast('Settings reset.', 'success') }} />
    </>
  )
}

const CATEGORIES = [['audio', 'Audio', Mic], ['camera', 'Camera', Camera], ['accessibility', 'Accessibility', Accessibility], ['emergency', 'Emergency', Siren], ['communication', 'Communication', Volume2], ['privacy', 'Privacy', ShieldCheck], ['general', 'General', SlidersHorizontal]]

export default function Settings() {
  const { settings, update, reset } = useSettings()
  const [cat, setCat] = useState('audio')
  const title = CATEGORIES.find((c) => c[0] === cat)[1]
  return (
    <div className="settings">
      <nav aria-label="Settings categories" className="settings__nav">
        {CATEGORIES.map(([key, label, Icon]) => (
          <button key={key} className="settings__tab" aria-current={cat === key ? 'page' : undefined} onClick={() => setCat(key)}><Icon size={17} aria-hidden="true" />{label}</button>
        ))}
      </nav>
      <section className="card settings__panel" aria-label={title}>
        <h2 className="settings__title">{title}</h2>
        {cat === 'audio' && <AudioPanel s={settings} set={update} />}
        {cat === 'camera' && <CameraPanel s={settings} set={update} />}
        {cat === 'emergency' && <EmergencyPanel s={settings} set={update} />}
        {cat === 'accessibility' && <AccessibilityPanel s={settings} set={update} />}
        {cat === 'communication' && <CommunicationPanel s={settings} set={update} />}
        {cat === 'privacy' && <PrivacyPanel s={settings} set={update} />}
        {cat === 'general' && <GeneralPanel reset={reset} />}
      </section>
    </div>
  )
}
