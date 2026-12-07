const $ = (id) => document.getElementById(id)
getSettings().then((s) => { $('backendUrl').value = s.backendUrl; $('studioUrl').value = s.studioUrl; $('accessToken').value = s.accessToken })
$('saveBtn').onclick = async () => {
  try {
    const backendUrl = new URL($('backendUrl').value.trim() || DEFAULTS.backendUrl)
    const studioUrl = new URL($('studioUrl').value.trim() || DEFAULTS.studioUrl)
    if (!['localhost', '127.0.0.1'].includes(backendUrl.hostname)) {
      const granted = await chrome.permissions.request({ origins: [`${backendUrl.origin}/*`] })
      if (!granted) throw new Error(`Permission to reach ${backendUrl.origin} was denied`)
    }
    await chrome.storage.sync.set({ backendUrl: backendUrl.origin + backendUrl.pathname.replace(/\/$/, ''), studioUrl: studioUrl.href.replace(/\/$/, ''), accessToken: $('accessToken').value.trim() })
    $('status').textContent = 'Saved.'
  } catch (e) { $('status').textContent = e.message; $('status').className = 'status err' }
}
