export async function processAudio(file, { speechSensitivity } = {}) {
  const body = new FormData()
  body.append('file', file, file.name)
  if (speechSensitivity) body.append('speech_sensitivity', speechSensitivity)
  const response = await fetch('/api/audio/process', { method: 'POST', body })
  const result = await response.json().catch(() => ({}))
  if (!response.ok) {
    throw new Error(result?.error?.message || `Transcription failed (HTTP ${response.status}).`)
  }
  return { ...result, fileName: file.name, demo: false }
}

export async function analyzeAudio(file) {
  const body = new FormData()
  body.append('file', file, file.name)
  const response = await fetch('/api/audio/analyze', { method: 'POST', body })
  const result = await response.json().catch(() => ({}))
  if (!response.ok) throw new Error(result?.error?.message || `Audio analysis failed (HTTP ${response.status}).`)
  return result
}

async function liveRequest(path, body) {
  const response = await fetch(`/api/audio/live/${path}`, { method: path.startsWith('events') ? 'GET' : 'POST', ...(body ? { body } : {}) })
  const result = await response.json().catch(() => ({}))
  if (!response.ok) throw new Error(result?.error?.message || `Live audio request failed (HTTP ${response.status}).`)
  return result
}

export const startLiveDiarization = (speechSensitivity = 'normal', expectedSpeakers = 'auto', speakerLabels = false) => liveRequest(`start?speech_sensitivity=${encodeURIComponent(speechSensitivity)}&expected_speakers=${encodeURIComponent(expectedSpeakers)}&speaker_labels=${speakerLabels}`)
export const getLiveDiarizationEvents = (sessionId) => liveRequest(`events?session_id=${encodeURIComponent(sessionId)}`)
export const sendLiveDiarizationChunk = (sessionId, blob) => {
  const body = new FormData()
  body.append('session_id', sessionId)
  body.append('file', blob, 'live-chunk.wav')
  return liveRequest('chunk', body)
}
export const stopLiveDiarization = (sessionId) => {
  const body = new FormData()
  body.append('session_id', sessionId)
  return liveRequest('stop', body)
}

// Accepts WhatsApp voice notes (.opus/.ogg), plus common formats. Browsers often report no MIME type for .opus, so check the extension too.
export const MAX_AUDIO_MB = 25
export function validateAudioFile(file) {
  const okExt = /\.(opus|ogg|oga|mp3|m4a|aac|wav|webm|amr)$/i.test(file.name)
  if (!file.type.startsWith('audio/') && !okExt) return 'This does not look like an audio file. Try .opus, .ogg, .mp3, .m4a or .wav.'
  if (file.size > MAX_AUDIO_MB * 1024 * 1024) return `This file is larger than ${MAX_AUDIO_MB} MB.`
  if (file.size === 0) return 'This file is empty.'
  return ''
}
