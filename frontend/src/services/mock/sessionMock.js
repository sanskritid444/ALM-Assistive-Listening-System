// DEMO ONLY: imitates the future /ws/session WebSocket. No microphone is used and nothing is recognised.
// Event shape matches the planned backend: { type:'transcript', id, time, speaker, text, confidence }
const LINES = [
  ['Speaker 1', 'Your appointment has moved to three o’clock.', 0.93],
  ['Speaker 2', 'Thank you, I will be there.', 0.88],
  ['Speaker 1', 'Please bring your documents with you.', 0.91],
  ['Speaker 3', 'The doctor will see you shortly.', 0.67],
  ['Speaker 2', 'Can you repeat that, please?', 0.82],
]
export function createMockSession({ onStatus, onEvent }) {
  let timer, i = 0
  return {
    connect() {
      onStatus('connecting')
      setTimeout(() => {
        onStatus('connected')
        timer = setInterval(() => {
          const [speaker, text, confidence] = LINES[i++ % LINES.length]
          onEvent({ type: 'transcript', id: crypto.randomUUID(), time: new Date().toLocaleTimeString([], { hour12: false }), speaker, text, confidence })
        }, 2800)
      }, 700)
    },
    disconnect() { clearInterval(timer); onStatus('disconnected') },
  }
}
