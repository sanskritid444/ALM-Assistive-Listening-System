// Builds a text-to-speech utterance using the user's saved speech settings.
// Backend path later: POST /api/tts/speak (eSpeak NG). Until then this uses the browser voice.
export function makeUtterance(text, { speechRate, speechVolume, voiceURI }) {
  const u = new SpeechSynthesisUtterance(text)
  u.rate = speechRate
  u.volume = speechVolume
  const voice = voiceURI && window.speechSynthesis.getVoices().find((v) => v.voiceURI === voiceURI)
  if (voice) u.voice = voice
  return u
}
