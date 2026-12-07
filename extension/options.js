const $ = (id) => document.getElementById(id)
getSettings().then((s) => { $('backendUrl').value = s.backendUrl; $('studioUrl').value = s.studioUrl; $('accessToken').value = s.accessToken })
$('saveBtn').onclick = async () => {
  try {
    const backendUrl = new URL($('backendUrl').value.trim() || DEFAULTS.backendUrl)
    const studioUrl = new URL($('studioUrl').value.trim() || DEFAULTS.studioUrl)
    const accessToken = $('accessToken').value.trim()
    if (accessToken && backendUrl.protocol !== 'https:' && !isLocal(backendUrl.href)) throw new Error('An access token can only be sent to an https:// backend')
    if (!isLocal(backendUrl.href)) {
      const granted = await chrome.permissions.request({ origins: [`${backendUrl.origin}/*`] })
      if (!granted) throw new Error(`Permission to reach ${backendUrl.origin} was denied`)
    }
    await chrome.storage.sync.set({ backendUrl: backendUrl.origin + backendUrl.pathname.replace(/\/$/, ''), studioUrl: studioUrl.href.replace(/\/$/, '') })
    await chrome.storage.local.set({ accessToken, tokenOrigin: backendUrl.origin })
    $('status').textContent = 'Saved.'
  } catch (e) { $('status').textContent = e.message; $('status').className = 'status err' }
}
