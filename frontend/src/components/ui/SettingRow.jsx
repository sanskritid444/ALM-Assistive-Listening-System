// Small building blocks for the Settings page. Every control has an accessible name.
export function SettingRow({ label, hint, children }) {
  return (
    <div className="srow">
      <div className="srow__text"><strong>{label}</strong>{hint && <p className="muted small">{hint}</p>}</div>
      <div className="srow__ctl">{children}</div>
    </div>
  )
}
export function Segmented({ label, value, options, onChange }) {
  return (
    <div className="tabs" role="group" aria-label={label}>
      {options.map(([v, text]) => <button key={v} aria-pressed={value === v} onClick={() => onChange(v)}>{text}</button>)}
    </div>
  )
}
export function Switch({ label, checked, onChange }) {
  return <input type="checkbox" role="switch" className="switch" aria-label={label} checked={checked} onChange={(e) => onChange(e.target.checked)} />
}
