const $ = (id) => document.getElementById(id)
let page = null

function status(msg, err = false) { $('status').textContent = msg; $('status').className = err ? 'status err' : 'status' }
const fmtUsage = (u) => (u ? `${u.model} · ${u.input_tokens} in / ${u.output_tokens} out · ${(u.latency_ms / 1000).toFixed(1)}s · $${u.cost_usd.toFixed(5)}` : '')

async function run(btn, label, fn) {
  const buttons = document.querySelectorAll('button')
  buttons.forEach((b) => (b.disabled = true))
  status(label)
  try { await fn() } catch (e) { status(e.message || String(e), true) } finally {
    buttons.forEach((b) => (b.disabled = false))
    $('saveSel').disabled = !page?.selection
  }
}

async function init() {
  const settings = await getSettings()
  $('openStudio').onclick = () => chrome.tabs.create({ url: `${settings.studioUrl}/#extension` })
  studioApi('/health').then(() => $('health').classList.add('ok')).catch(() => {
    $('health').classList.add('bad')
    status(`Backend not reachable at ${settings.backendUrl}. Start it or change it in Settings.`, true)
  })
  studioApi('/llm/models').then(({ models }) => {
    $('model').innerHTML = models.map((m) => `<option value="${m.id}">${m.provider} · ${m.name}</option>`).join('')
  }).catch(() => {})
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true })
  try {
    page = await extractFromTab(tab.id)
    $('title').textContent = page.title
    $('meta').textContent = `${page.site} · ${page.text.split(/\s+/).filter(Boolean).length.toLocaleString()} words`
    $('saveSel').disabled = !page.selection
  } catch {
    $('title').textContent = 'This page cannot be read'
    $('meta').textContent = 'Chrome blocks extensions on chrome:// pages and the Web Store.'
    document.querySelectorAll('button').forEach((b) => (b.disabled = true))
  }
}

$('save').onclick = () => run($('save'), 'Saving page…', async () => {
  const r = await studioApi('/clipper/page', { url: page.url, title: page.title, text: page.text })
  status(`Saved ${r.chunks} chunks (${r.category})${r.replaced ? ', replaced the earlier copy' : ''}${r.redactions ? `, ${r.redactions} PII items redacted` : ''}.`)
})
$('saveSel').onclick = () => run($('saveSel'), 'Saving selection…', async () => {
  const r = await studioApi('/clipper/page', { url: page.url, title: page.title, text: page.selection, selection: true })
  status(`Saved selection as ${r.chunks} chunk(s).`)
})
$('summarize').onclick = () => run($('summarize'), 'Summarizing… (local CPU models can take a minute)', async () => {
  $('output').textContent = ''
  const r = await studioApi('/clipper/summarize', {
    url: page.url, title: page.title, text: page.text, style: $('style').value, model: $('model').value || null, save: $('saveSummary').checked,
  })
  $('output').textContent = r.summary
  status(`${r.strategy === 'map_reduce' ? `Map-reduce over ${r.chunks} chunks` : 'Single pass'} · ${fmtUsage(r.usage)}${r.saved ? ' · saved' : ''}`)
})
const ask = () => run($('ask'), 'Thinking…', async () => {
  if (!$('question').value.trim()) return status('Type a question first.', true)
  $('output').textContent = ''
  const r = await studioApi('/clipper/ask', { url: page.url, title: page.title, text: page.text, question: $('question').value, model: $('model').value || null })
  $('output').textContent = r.answer
  status(fmtUsage(r.usage))
})
$('ask').onclick = ask
$('question').onkeydown = (e) => { if (e.key === 'Enter') ask() }
init()
