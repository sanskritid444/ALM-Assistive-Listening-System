import { useEffect, useState } from 'react'
// Browsers load their voice list asynchronously, so listen for it.
export default function useVoices() {
  const supported = 'speechSynthesis' in window
  const [voices, setVoices] = useState(() => (supported ? window.speechSynthesis.getVoices() : []))
  useEffect(() => {
    if (!supported) return
    const load = () => setVoices(window.speechSynthesis.getVoices())
    load(); window.speechSynthesis.addEventListener('voiceschanged', load)
    return () => window.speechSynthesis.removeEventListener('voiceschanged', load)
  }, [supported])
  return voices
}
