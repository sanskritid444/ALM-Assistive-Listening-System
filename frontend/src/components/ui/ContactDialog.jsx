import { useEffect, useRef, useState } from 'react'

// Only digits count toward the length; the rest of the characters just have to be common phone punctuation.
export function isValidPhone(value) {
  const v = value.trim()
  const digits = v.replace(/\D/g, '').length
  return /^\+?[\d\s().-]+$/.test(v) && digits >= 6 && digits <= 15
}

// Add or edit an emergency contact. `contact` is null when adding.
export default function ContactDialog({ open, contact, onSave, onCancel }) {
  const ref = useRef(null)
  const [form, setForm] = useState({ name: '', phone: '', email: '', relation: '' })
  const [error, setError] = useState('')
  useEffect(() => {
    const d = ref.current
    if (open && !d.open) { setForm({ name: '', phone: '', email: '', relation: '', ...(contact || {}) }); setError(''); d.showModal() }
    if (!open && d.open) d.close()
  }, [open, contact])
  const set = (k) => (e) => setForm((f) => ({ ...f, [k]: e.target.value }))
  function submit(e) {
    e.preventDefault()
    if (!form.name.trim()) return setError('Enter a name.')
    if (!isValidPhone(form.phone)) return setError('Enter a valid phone number: 6 to 15 digits. Spaces, brackets, dashes and a leading + are allowed.')
    if (form.email.trim() && !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(form.email.trim())) return setError('Enter a valid email address, or leave the email field blank.')
    onSave({ ...form, name: form.name.trim(), phone: form.phone.trim(), email: form.email.trim(), relation: form.relation.trim() })
  }
  return (
    <dialog ref={ref} className="dialog" onCancel={onCancel} aria-labelledby="contact-title">
      <form onSubmit={submit} noValidate className="form">
        <h3 id="contact-title">{contact ? 'Edit contact' : 'Add contact'}</h3>
        <label>Name<input value={form.name} onChange={set('name')} autoComplete="off" required /></label>
        <label>Phone number<input value={form.phone} onChange={set('phone')} inputMode="tel" autoComplete="off" required /></label>
        <label>Email for emergency alerts (optional)<input type="email" value={form.email || ''} onChange={set('email')} autoComplete="email" /></label>
        <label>Relationship (optional)<input value={form.relation} onChange={set('relation')} autoComplete="off" /></label>
        {error && <p className="form__error" role="alert">{error}</p>}
        <div className="dialog__actions">
          <button type="button" className="btn btn--ghost" onClick={onCancel}>Cancel</button>
          <button type="submit" className="btn">Save contact</button>
        </div>
      </form>
    </dialog>
  )
}
