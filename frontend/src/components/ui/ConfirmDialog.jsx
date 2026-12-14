import { useEffect, useRef } from 'react'

// Built on the native <dialog>: focus trapping, Esc to close and a backdrop come from the browser.
export default function ConfirmDialog({ open, title, body, confirmLabel, danger, onConfirm, onCancel }) {
  const ref = useRef(null)
  useEffect(() => {
    const d = ref.current
    if (open && !d.open) d.showModal()
    if (!open && d.open) d.close()
  }, [open])
  return (
    <dialog ref={ref} className="dialog" onCancel={onCancel} aria-labelledby="dlg-title">
      <h3 id="dlg-title">{title}</h3>
      <p className="muted">{body}</p>
      <div className="dialog__actions">
        <button className="btn btn--ghost" onClick={onCancel} autoFocus>Cancel</button>
        <button className={`btn ${danger ? 'btn--critical' : ''}`} onClick={onConfirm}>{confirmLabel}</button>
      </div>
    </dialog>
  )
}
