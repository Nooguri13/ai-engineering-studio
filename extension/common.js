// Shared by the popup, options page and service worker (loaded with <script> or importScripts).
const DEFAULTS = { backendUrl: 'http://localhost:8000', studioUrl: 'http://localhost:5173', accessToken: '' }

async function getSettings() {
  // The access token stays in local storage so Chrome sync doesn't copy it to other devices.
  // It is tied to the backend it was saved for, so a backend URL synced from another device never receives it.
  const { accessToken = '', tokenOrigin = '' } = await chrome.storage.local.get(['accessToken', 'tokenOrigin'])
  const s = { ...DEFAULTS, ...(await chrome.storage.sync.get(['backendUrl', 'studioUrl'])) }
  return { ...s, accessToken: tokenOrigin === new URL(s.backendUrl).origin ? accessToken : '' }
}

const isLocal = (url) => ['localhost', '127.0.0.1'].includes(new URL(url).hostname)

async function studioApi(path, body) {
  const { backendUrl, accessToken } = await getSettings()
  // Needed only when the Studio runs with AUTH_MODE=supabase (copy it from the Studio's Browser Extension page).
  if (accessToken && !backendUrl.startsWith('https:') && !isLocal(backendUrl)) throw new Error('Use an https:// backend URL to send your access token')
  const auth = accessToken ? { Authorization: `Bearer ${accessToken}` } : {}
  const res = await fetch(`${backendUrl.replace(/\/$/, '')}/api${path}`, body === undefined ? { headers: auth } : {
    method: 'POST', headers: { 'Content-Type': 'application/json', ...auth }, body: JSON.stringify(body),
  })
  const data = await res.json().catch(() => ({}))
  if (!res.ok) throw new Error(typeof data.detail === 'string' ? data.detail : `Request failed (${res.status})`)
  return data
}

// Runs inside the web page via chrome.scripting.executeScript, so it must be self-contained.
function extractPage() {
  const pick = () => {
    for (const sel of ['article', 'main', '[role="main"]', '#content', '.post', '.article']) {
      const el = document.querySelector(sel)
      if (el && el.innerText.trim().length > 400) return el
    }
    return document.body
  }
  const root = pick().cloneNode(true)
  root.querySelectorAll('script,style,noscript,svg,iframe,nav,header,footer,aside,form,button,[aria-hidden="true"],.ads,.advert,.cookie')
    .forEach((n) => n.remove())
  // innerText needs layout, so measure the cleaned clone off-screen.
  const holder = document.createElement('div')
  holder.style.cssText = 'position:fixed;left:-99999px;top:0;width:1000px'
  holder.appendChild(root)
  document.documentElement.appendChild(holder)
  const text = root.innerText
  holder.remove()
  const meta = (n) => document.querySelector(`meta[name="${n}"],meta[property="${n}"]`)?.content || ''
  return {
    url: location.href,
    title: document.title || meta('og:title') || location.hostname,
    site: meta('og:site_name') || location.hostname,
    description: meta('description') || meta('og:description'),
    selection: String(window.getSelection() || '').trim(),
    text: text.replace(/[ \t]+\n/g, '\n').replace(/\n{3,}/g, '\n\n').trim(),
  }
}

async function extractFromTab(tabId) {
  const [{ result }] = await chrome.scripting.executeScript({ target: { tabId }, func: extractPage })
  return result
}
