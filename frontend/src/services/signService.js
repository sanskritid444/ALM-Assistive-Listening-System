export const CONFIDENCE_THRESHOLD = 0.6

const FRAME_COUNT = 40
const FRAME_INTERVAL_MS = 100
const MAX_FRAME_EDGE = 480
const JPEG_QUALITY = 0.72

const delay = (ms) => new Promise((resolve) => setTimeout(resolve, ms))

export async function mapTextToSigns(text, signal) {
  const response = await fetch('/api/sign/reverse', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text }),
    signal,
  })
  const result = await response.json().catch(() => ({}))
  if (!response.ok) throw new Error(result?.error?.message || `Sign mapping failed (HTTP ${response.status}).`)
  return result
}

function frameData(video, canvas, context) {
  const scale = Math.min(1, MAX_FRAME_EDGE / Math.max(video.videoWidth, video.videoHeight))
  canvas.width = Math.max(1, Math.round(video.videoWidth * scale))
  canvas.height = Math.max(1, Math.round(video.videoHeight * scale))
  context.drawImage(video, 0, 0, canvas.width, canvas.height)
  return canvas.toDataURL('image/jpeg', JPEG_QUALITY).split(',')[1]
}

export function createRecognizer({ video, onPrediction, onError } = {}) {
  let stopped = false

  async function run() {
    if (!video) {
      onError?.(new Error('Camera preview is unavailable. Stop and start the camera again.'))
      return
    }

    const canvas = document.createElement('canvas')
    const context = canvas.getContext('2d', { alpha: false })
    if (!context) {
      onError?.(new Error('This browser could not prepare camera frames for recognition.'))
      return
    }

    while (!stopped) {
      if (video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA || !video.videoWidth) {
        await delay(100)
        continue
      }

      const frames = []
      for (let i = 0; i < FRAME_COUNT && !stopped; i += 1) {
        if (video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA && video.videoWidth) {
          frames.push(frameData(video, canvas, context))
        }
        await delay(FRAME_INTERVAL_MS)
      }
      if (stopped || frames.length === 0) continue

      try {
        const response = await fetch('/api/sign/predict', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ frames, timestamp: Date.now() / 1000 }),
        })
        const result = await response.json().catch(() => ({}))
        if (!response.ok) throw new Error(result?.error?.message || `Sign recognition failed (HTTP ${response.status}).`)
        onPrediction?.({ ...result, id: `${Date.now()}-${Math.random()}`, timestamp: result.timestamp * 1000 })
      } catch (error) {
        stopped = true
        onError?.(error)
      }
    }
  }

  return {
    start() { stopped = false; void run() },
    stop() { stopped = true },
  }
}
