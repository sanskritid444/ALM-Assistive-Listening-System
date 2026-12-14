export async function sendEmergencyLocationEmail(payload) {
  const response = await fetch('/api/emergency/email-location', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
  const result = await response.json().catch(() => ({}))
  if (!response.ok) throw new Error(result?.error?.message || `Emergency email failed (HTTP ${response.status}).`)
  return result
}
