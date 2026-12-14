import { useEffect, useState } from 'react'
import { Play, Square, TriangleAlert, Search, ExternalLink } from 'lucide-react'
import { ISL_VOCABULARY, ISL_ALIASES, ISL_CLIPS } from '../data/islVocabulary.js'
import { mapTextToSigns } from '../services/signService.js'

const DICTIONARY_INDEX = 'https://raw.githubusercontent.com/AI4Bharat/sign-language.ai4bharat.org/master/data/all_videos.json'
const DICTIONARY_PAGE = 'https://islrtc.nic.in/isl-dictionary/'
let dictionaryIndexPromise

function loadDictionaryIndex() {
  if (!dictionaryIndexPromise) {
    dictionaryIndexPromise = fetch(DICTIONARY_INDEX).then((response) => {
      if (!response.ok) throw new Error('Dictionary search is unavailable right now.')
      return response.json()
    }).catch((error) => { dictionaryIndexPromise = null; throw error })
  }
  return dictionaryIndexPromise
}

function DictionaryLookup({ initialTerm }) {
  const [term, setTerm] = useState(initialTerm)
  const [items, setItems] = useState([])
  const [selected, setSelected] = useState(null)
  const [status, setStatus] = useState('')
  const [loading, setLoading] = useState(false)

  async function search(event) {
    event.preventDefault()
    const query = term.trim().toLowerCase()
    if (!query) return
    setLoading(true); setStatus(''); setSelected(null)
    try {
      const data = await loadDictionaryIndex()
      const matches = (Array.isArray(data) ? data : []).filter((item) => String(item.Title || '').toLowerCase().includes(query)).slice(0, 8)
      setItems(matches)
      if (!matches.length) setStatus('No matching dictionary entries. Try another spelling or the English gloss.')
    } catch {
      setStatus('Could not load the online dictionary. You can open the full dictionary instead.')
      setItems([])
    } finally { setLoading(false) }
  }

  const embedUrl = (item) => {
    try {
      const url = new URL(item.URL)
      if (url.hostname === 'youtu.be') return `https://www.youtube-nocookie.com/embed/${url.pathname.slice(1)}`
      if (url.hostname.endsWith('youtube.com')) {
        const id = url.searchParams.get('v') || url.pathname.match(/\/embed\/([^/]+)/)?.[1]
        if (id) return `https://www.youtube-nocookie.com/embed/${id}`
      }
    } catch { /* invalid or non-YouTube source: show the source link instead */ }
    return null
  }

  return (
    <details className="isl-dictionary">
      <summary>Search more ISL signs</summary>
      <p className="small muted">Search the AI4Bharat index of ISLRTC dictionary videos. These are reference signs; context and regional variation can affect the right choice.</p>
      <form className="row" onSubmit={search}>
        <input aria-label="Search ISL dictionary" value={term} onChange={(e) => setTerm(e.target.value)} placeholder="Search a word" />
        <button className="btn btn--ghost btn--sm" type="submit" disabled={loading}><Search size={15} aria-hidden="true" />{loading ? 'Searching…' : 'Search'}</button>
      </form>
      {status && <p className="small muted" role="status">{status}</p>}
      {items.length > 0 && <ul className="list">{items.map((item, i) => <li className="line" key={`${item.URL || item.Title}-${i}`}>
        <button className="link" type="button" onClick={() => setSelected(item)}>{item.Title || 'Untitled sign'}{item.Domain ? ` · ${item.Domain}` : ''}</button>
        {item.Source && <span className="muted small">Source: {item.Source}</span>}
      </li>)}</ul>}
      {selected && (embedUrl(selected)
        ? <iframe className="signclip" src={embedUrl(selected)} title={`ISL dictionary sign: ${selected.Title}`} allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" allowFullScreen />
        : <a className="link" href={selected.URL} target="_blank" rel="noreferrer">Open selected sign <ExternalLink size={14} aria-hidden="true" /></a>)}
      <p className="small"><a href={DICTIONARY_PAGE} target="_blank" rel="noreferrer">Open official ISLRTC dictionary <ExternalLink size={14} aria-hidden="true" /></a></p>
      <p className="small muted">Dictionary videos indexed by AI4Bharat; credits: ISLRTC, RKMVERI and WinVinaya.</p>
    </details>
  )
}

// Speech-to-sign output for one line of text, using the backend mapper when available.
// Only words that have a sign clip are shown as signs; everything else is listed openly so nobody thinks
// this is full ISL translation. Clips come from frontend/public/sign_clips/ (Member 2's sign_clips folder).
function matchSigns(text) {
  const tokens = text.toLowerCase().replace(/[^a-z\s]/g, ' ').split(/\s+/).filter(Boolean)
  const known = [], unknown = []
  const functionWords = new Set('a an the and or but if to of in on at for from with by as is am are was were be been being do does did have has had can could will would shall should may might must'.split(' '))
  for (let i = 0; i < tokens.length; i++) {
    const pair = `${tokens[i]} ${tokens[i + 1] ?? ''}`.trim()
    const pairKey = ISL_ALIASES[pair] ?? pair
    if (tokens[i + 1] && ISL_VOCABULARY.has(pairKey)) { known.push(pairKey); i++; continue } // e.g. "thank you"
    const key = ISL_ALIASES[tokens[i]] ?? tokens[i]
    if (ISL_VOCABULARY.has(key)) known.push(key); else if (!functionWords.has(tokens[i])) unknown.push(tokens[i])
  }
  return { mapping: [...new Set(known)].map((word) => ({ word, asset: ISL_CLIPS[word] })), unknown: [...new Set(unknown)], source: 'local' }
}

export default function SignOutput({ text }) {
  const [playing, setPlaying] = useState(-1) // index of the clip being played, -1 = stopped
  const [missing, setMissing] = useState(false)
  const [result, setResult] = useState(null)
  useEffect(() => {
    setPlaying(-1); setMissing(false); setResult(null)
    if (!text) return undefined
    const controller = new AbortController()
    mapTextToSigns(text, controller.signal)
      .then((r) => setResult({
        mapping: r.mapping.filter((m) => m.sign_available && m.asset).map((m) => ({ word: m.word, asset: m.asset })),
        unknown: r.mapping.filter((m) => !m.sign_available).map((m) => m.word),
        source: 'backend',
        emergencySuggested: r.emergency_suggested,
        matchedEmergencyWord: r.matched_emergency_word,
      }))
      .catch((error) => {
        if (error.name !== 'AbortError') setResult(matchSigns(text))
      })
    return () => controller.abort()
  }, [text])
  if (!text) return <p className="muted">Signs for recognised text appear here.</p>
  const mapping = result ?? matchSigns(text)
  const { unknown } = mapping
  const next = () => setPlaying((i) => (i + 1 < mapping.mapping.length ? i + 1 : -1))
  return (
    <>
      <p className="small muted">{mapping.source === 'backend' ? 'Mapped by the local ISL vocabulary service.' : 'Using the local word list because the backend mapping is unavailable.'} Available word-level sign clips are shown below.</p>
      <div className="chips">{mapping.mapping.length ? mapping.mapping.map((m, i) => <span key={`${m.asset}-${i}`} className={`chip ${i === playing ? 'chip--now' : ''}`}>{m.word}</span>) : <span className="muted small">No supported signs in this text.</span>}</div>
      {mapping.emergencySuggested && <p className="note">The text includes “{mapping.matchedEmergencyWord}”. Review it and decide whether action is needed.</p>}
      {mapping.mapping.length > 0 && (playing < 0
        ? <button className="btn btn--ghost btn--sm" onClick={() => { setMissing(false); setPlaying(0) }}><Play size={15} aria-hidden="true" />Play signs</button>
        : <button className="btn btn--ghost btn--sm" onClick={() => setPlaying(-1)}><Square size={15} aria-hidden="true" />Stop</button>)}
      {playing >= 0 && (
        <video key={`${mapping.mapping[playing].asset}-${playing}`} className="signclip" src={`/sign_clips/${mapping.mapping[playing].asset}`} autoPlay muted playsInline controls
          aria-label={`Sign for ${mapping.mapping[playing].word}`} onEnded={next} onError={() => { setMissing(true); setPlaying(-1) }} />
      )}
      {missing && <p className="small form__error" role="alert"><TriangleAlert size={14} aria-hidden="true" /> Sign clips not found. Copy the sign_clips folder into frontend/public/sign_clips and reload.</p>}
      <p className="small"><strong>No local clip for:</strong> <span className="muted">{unknown.join(', ') || 'none'}</span></p>
      {unknown.length > 0 && <DictionaryLookup initialTerm={unknown[0]} />}
    </>
  )
}
