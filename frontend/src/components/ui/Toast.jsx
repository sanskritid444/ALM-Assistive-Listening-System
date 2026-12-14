import { createContext, useCallback, useContext, useState } from 'react'
import { CircleCheck, Info, TriangleAlert } from 'lucide-react'

const ToastContext = createContext(null)
const ICONS = { success: CircleCheck, info: Info, error: TriangleAlert }

// Usage: const toast = useToast(); toast('Saved', 'success')
export function ToastProvider({ children }) {
  const [items, setItems] = useState([])
  const push = useCallback((message, kind = 'info') => {
    const id = crypto.randomUUID()
    setItems((l) => [...l, { id, message, kind }])
    setTimeout(() => setItems((l) => l.filter((t) => t.id !== id)), 4000)
  }, [])
  return (
    <ToastContext.Provider value={push}>
      {children}
      {/* role=status announces new toasts to screen readers */}
      <div className="toasts" role="status" aria-live="polite">
        {items.map(({ id, message, kind }) => {
          const Icon = ICONS[kind]
          return <div key={id} className={`toast toast--${kind}`}><Icon size={16} aria-hidden="true" />{message}</div>
        })}
      </div>
    </ToastContext.Provider>
  )
}
export const useToast = () => useContext(ToastContext)
