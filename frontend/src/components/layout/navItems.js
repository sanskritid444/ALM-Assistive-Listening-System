import { LayoutDashboard, AudioLines, Ear, Hand, MessagesSquare, Siren, History, Settings } from 'lucide-react'

// Single source of truth for sidebar, topbar titles and routes.
export const NAV_ITEMS = [
  { path: '/', label: 'Overview', icon: LayoutDashboard, subtitle: 'Your devices, alerts and recent activity' },
  { path: '/live-assist', label: 'Live Assist', icon: AudioLines, subtitle: 'Real-time captions with optional speaker labels', next: 'Live transcript panel, optional speaker labels, and ISL output area.' },
  { path: '/sound-awareness', label: 'Sound Awareness', icon: Ear, subtitle: 'Environmental sound monitoring', next: 'Event timeline, severity levels, prominent critical alerts and alert history.' },
  { path: '/sign-language', label: 'Sign Language', icon: Hand, subtitle: 'Camera recognition for 67 signs', next: 'Use the camera to recognize an individual sign.' },
  { path: '/communication', label: 'Communication', icon: MessagesSquare, subtitle: 'Text-to-speech, speech-to-text and audio upload', next: 'Text input, audio and WhatsApp voice-note upload, playback and sign output.' },
  { path: '/emergency', label: 'Emergency', icon: Siren, subtitle: 'Contacts and quick replies you control', next: 'Large quick-action buttons, contact management and confirmation dialogs.' },
  { path: '/history', label: 'Activity History', icon: History, subtitle: 'Search and review past events', next: 'Filterable timeline of transcripts, sounds, signs, uploads and emergency actions.' },
  { path: '/settings', label: 'Settings', icon: Settings, subtitle: 'Audio, camera, accessibility and privacy', next: 'Seven categories of settings, saved locally in your browser.' },
]
