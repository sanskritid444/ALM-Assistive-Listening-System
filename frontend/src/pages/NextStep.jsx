import { Construction } from 'lucide-react'

// Honest stand-in for pages that are not built yet (no fake controls).
export default function NextStep({ item }) {
  return (
    <div className="empty">
      <div className="empty__icon"><Construction size={22} aria-hidden="true" /></div>
      <h2>{item.label} is not built yet</h2>
      <p>Coming in the next step: {item.next}</p>
    </div>
  )
}
