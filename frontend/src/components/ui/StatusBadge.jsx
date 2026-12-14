import { CircleCheck, Radio, Pause, ShieldOff, TriangleAlert } from 'lucide-react'

// Five required monitoring states. Each has an icon AND a text label, never colour alone.
export const STATUS = {
  available: { label: 'Available', icon: CircleCheck },
  active: { label: 'Active', icon: Radio },
  paused: { label: 'Paused', icon: Pause },
  denied: { label: 'Permission denied', icon: ShieldOff },
  error: { label: 'Error', icon: TriangleAlert },
}

export default function StatusBadge({ status }) {
  const { label, icon: Icon } = STATUS[status] ?? STATUS.error
  return <span className={`badge badge--${status}`}><Icon size={13} aria-hidden="true" />{label}</span>
}
