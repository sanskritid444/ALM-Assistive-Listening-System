// DEMO ONLY: waits, then returns a fixed transcript. It never reads the uploaded audio.
// Real flow later: POST /api/audio/process -> id, then poll GET /api/audio/status/{id} -> { status, transcript, confidence }.
export function processAudioMock(file) {
  return new Promise((resolve) => setTimeout(() => resolve({
    transcript: 'Please bring your documents to the doctor at three o’clock.', confidence: 0.86, fileName: file.name, demo: true,
  }), 2500))
}
