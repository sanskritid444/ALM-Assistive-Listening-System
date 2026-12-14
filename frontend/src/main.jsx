import React from 'react'
import { createRoot } from 'react-dom/client'
import { BrowserRouter } from 'react-router-dom'
import '@fontsource-variable/inter'
import './styles/global.css'
import { ToastProvider } from './components/ui/Toast.jsx'
import { HistoryProvider } from './context/HistoryContext.jsx'
import { SettingsProvider } from './context/SettingsContext.jsx'
import { BackendProvider } from './context/BackendContext.jsx'
import App from './App.jsx'

createRoot(document.getElementById('root')).render(
  <React.StrictMode><BrowserRouter><ToastProvider><BackendProvider><SettingsProvider><HistoryProvider><App /></HistoryProvider></SettingsProvider></BackendProvider></ToastProvider></BrowserRouter></React.StrictMode>
)
