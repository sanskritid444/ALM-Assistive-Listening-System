// DEMO ONLY: random predictions that ignore the camera image. NOT output of the ISL classifier.
// Real shape (from Member 2): {type:'sign', model:'isl_classifier', label, confidence, timestamp}.
// 'demo_mock' is used here so mock results can never be mistaken for real ones.
export const CONFIDENCE_THRESHOLD = 0.6 // same as the real model's threshold
import { ISL_SIGN_LABELS } from '../../data/islVocabulary.js'
const DEMO_LABELS = ISL_SIGN_LABELS // random picks from the active model's labels
export function createMockRecognizer({ onPrediction }) {
  let timer
  return {
    start() {
      timer = setInterval(() => {
        const confidence = +(0.35 + Math.random() * 0.6).toFixed(2)
        onPrediction({ type: 'sign', model: 'demo_mock', id: crypto.randomUUID(), label: DEMO_LABELS[Math.floor(Math.random() * DEMO_LABELS.length)], confidence, timestamp: Date.now() })
      }, 2500)
    },
    stop() { clearInterval(timer) },
  }
}
