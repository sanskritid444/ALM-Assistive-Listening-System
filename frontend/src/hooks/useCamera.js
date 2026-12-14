import { useCallback, useEffect, useRef, useState } from 'react'

// Real camera access via getUserMedia. Permission is requested only when start() is called.
// status: idle | requesting | active | denied | error
const MESSAGES = {
  NotAllowedError: ['denied', 'Camera access is blocked. Allow it in your browser’s site settings, then try again.'],
  NotFoundError: ['error', 'No camera was found on this device.'],
  OverconstrainedError: ['error', 'The camera chosen in Settings is not available. Pick another one in Settings.'],
  NotReadableError: ['error', 'The camera is in use by another app. Close it and try again.'],
}
export default function useCamera(deviceId = '') {
  const videoRef = useRef(null)
  const streamRef = useRef(null)
  const [status, setStatus] = useState('idle')
  const [message, setMessage] = useState('')

  const stop = useCallback(() => {
    streamRef.current?.getTracks().forEach((t) => t.stop()) // turns the camera light off
    streamRef.current = null
    if (videoRef.current) videoRef.current.srcObject = null
    setStatus('idle'); setMessage('')
  }, [])

  const start = useCallback(async () => {
    if (!navigator.mediaDevices?.getUserMedia) { setStatus('error'); setMessage('This browser cannot access the camera. Use a current Chrome, Edge or Firefox over localhost or HTTPS.'); return }
    setStatus('requesting'); setMessage('')
    try {
      streamRef.current = await navigator.mediaDevices.getUserMedia({ video: { width: 1280, height: 720, ...(deviceId && { deviceId: { exact: deviceId } }) }, audio: false })
      videoRef.current.srcObject = streamRef.current
      setStatus('active')
    } catch (err) {
      const [s, m] = MESSAGES[err.name] ?? ['error', `Could not start the camera (${err.name}).`]
      setStatus(s); setMessage(m)
    }
  }, [deviceId])

  useEffect(() => () => streamRef.current?.getTracks().forEach((t) => t.stop()), []) // release on page leave
  return { videoRef, status, message, start, stop }
}
