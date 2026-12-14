import { useState } from 'react'
import { Phone, Plus, Pencil, Trash2, Copy, Info, Siren, UserX } from 'lucide-react'
import useLocalStorage from '../hooks/useLocalStorage.js'
import ConfirmDialog from '../components/ui/ConfirmDialog.jsx'
import ContactDialog from '../components/ui/ContactDialog.jsx'
import { useHistory } from '../context/HistoryContext.jsx'
import { useSettings } from '../context/SettingsContext.jsx'
import { makeUtterance } from '../services/speech.js'
import { useToast } from '../components/ui/Toast.jsx'

const QUICK = [['HELP', 'I need help.'], ['YES', 'Yes.'], ['NO', 'No.'], ['PLEASE', 'Please.'], ['EMERGENCY', 'I am Deaf. This is an emergency. I need help now.']]
const TEMPLATES = [
  'I am Deaf and cannot hear you. Please write or type your message.',
  'I need an ambulance. I am at this address:',
  'There is a fire. Please send the fire service.',
  'I am not safe. Please contact the police.',
]
const dialNumber = (p) => p.replace(/[^\d+]/g, '')

export default function Emergency() {
  const toast = useToast()
  const { log } = useHistory()
  const { settings, update } = useSettings()
  const [contacts, setContacts] = useLocalStorage('alm.emergency.contacts', [])
  const [shown, setShown] = useState(null)        // message displayed large
  const [editing, setEditing] = useState(undefined) // undefined = closed, null = new, object = edit
  const [toDelete, setToDelete] = useState(null)
  const [toCall, setToCall] = useState(null)

  function show(text, label) {
    setShown({ text, label })
    log('emergency', `Showed message: ${label}`, text)
    if (settings.speakQuickReplies && 'speechSynthesis' in window) { window.speechSynthesis.cancel(); window.speechSynthesis.speak(makeUtterance(text, settings)) }
  }
  function save(c) {
    setContacts((l) => (c.id ? l.map((x) => (x.id === c.id ? c : x)) : [...l, { ...c, id: crypto.randomUUID() }]))
    setEditing(undefined); toast(c.id ? 'Contact updated.' : 'Contact added.', 'success')
  }
  async function copy(text) {
    try { await navigator.clipboard.writeText(text); toast('Copied.', 'success') } catch { toast('Could not copy. Select the text and copy it manually.', 'error') }
  }

  return (
    <div className="stack">
      <section className="card" aria-label="Quick replies">
        <header className="card__head"><h3>Quick replies</h3><span className="small muted">Shows large text so others can read it</span></header>
        <div className="quick">
          {QUICK.filter(([label]) => label === 'EMERGENCY' || settings.quickReplies.includes(label)).map(([label, text]) => (
            <button key={label} className={`quick__btn ${label === 'EMERGENCY' ? 'quick__btn--crit' : ''}`} onClick={() => show(text, label)}>
              {label === 'EMERGENCY' && <Siren size={22} aria-hidden="true" />}{label}
            </button>
          ))}
        </div>
        {shown && (
          <div className="shown" role="status">
            <p>{shown.text}</p>
            <button className="btn btn--ghost btn--sm" onClick={() => setShown(null)}>Dismiss</button>
          </div>
        )}
        <label className="check"><input type="checkbox" checked={settings.speakQuickReplies} onChange={(e) => update('speakQuickReplies', e.target.checked)} />Also read quick replies aloud</label>
        <p className="note"><Info size={14} aria-hidden="true" /> These buttons never call or message anyone. They only display text.</p>
      </section>

      <section className="card" aria-label="Emergency contacts">
        <header className="card__head"><h3>Emergency contacts</h3><button className="btn btn--sm" onClick={() => setEditing(null)}><Plus size={15} aria-hidden="true" />Add contact</button></header>
        {contacts.length === 0 ? (
          <div className="empty empty--inline"><UserX size={22} aria-hidden="true" /><p>No contacts yet. Add someone who should be reachable in an emergency.</p></div>
        ) : (
          <ul className="list">
            {[...contacts].sort((a, b) => (b.id === settings.defaultContactId) - (a.id === settings.defaultContactId)).map((c) => (
              <li key={c.id} className="contact">
                <div><strong>{c.name}</strong>{c.id === settings.defaultContactId && <span className="badge badge--available" style={{ marginLeft: 8 }}>Default</span>}<p className="muted small">{c.phone}{c.email && ` · ${c.email}`}{c.relation && ` · ${c.relation}`}</p></div>
                <div className="row">
                  <button className="btn btn--sm" onClick={() => setToCall(c)}><Phone size={15} aria-hidden="true" />Call</button>
                  <button className="icon-btn icon-btn--static" onClick={() => setEditing(c)} aria-label={`Edit ${c.name}`}><Pencil size={15} aria-hidden="true" /></button>
                  <button className="icon-btn icon-btn--static" onClick={() => setToDelete(c)} aria-label={`Delete ${c.name}`}><Trash2 size={15} aria-hidden="true" /></button>
                </div>
              </li>
            ))}
          </ul>
        )}
        <p className="note"><Info size={14} aria-hidden="true" /> Contacts are saved only in this browser. An email address is optional and is used for emergency location emails only if that feature is configured and enabled.</p>
      </section>

      <section className="card" aria-label="Message templates">
        <h3>Message templates</h3>
        <ul className="list">
          {TEMPLATES.map((t) => (
            <li key={t} className="contact"><span>{t}</span>
              <div className="row"><button className="btn btn--ghost btn--sm" onClick={() => show(t, 'Template')}>Show large</button>
                <button className="btn btn--ghost btn--sm" onClick={() => copy(t)}><Copy size={15} aria-hidden="true" />Copy</button></div></li>
          ))}
        </ul>
        <p className="note"><Info size={14} aria-hidden="true" /> Confirmation before any call is always on. ALM never starts a call from a sign or sound prediction.</p>
      </section>

      <ContactDialog open={editing !== undefined} contact={editing} onSave={save} onCancel={() => setEditing(undefined)} />
      <ConfirmDialog open={!!toDelete} title={`Delete ${toDelete?.name}?`} body="This contact will be removed from this browser." confirmLabel="Delete contact" danger
        onCancel={() => setToDelete(null)} onConfirm={() => { setContacts((l) => l.filter((x) => x.id !== toDelete.id)); setToDelete(null); toast('Contact deleted.', 'success') }} />
      <ConfirmDialog open={!!toCall} title={`Call ${toCall?.name}?`} body={`This opens your computer’s calling app for ${toCall?.phone}. If none is installed, nothing will happen.`} confirmLabel="Open calling app"
        onCancel={() => setToCall(null)} onConfirm={() => { log('emergency', `Opened calling app for ${toCall.name}`); window.location.href = `tel:${dialNumber(toCall.phone)}`; setToCall(null) }} />
    </div>
  )
}
