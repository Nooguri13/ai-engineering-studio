importScripts('common.js')

chrome.runtime.onInstalled.addListener(() => {
  chrome.contextMenus.create({ id: 'save-selection', title: 'Save selection to AI Studio', contexts: ['selection'] })
  chrome.contextMenus.create({ id: 'save-page', title: 'Save page to AI Studio', contexts: ['page'] })
})

async function flash(tabId, text, color) {
  await chrome.action.setBadgeBackgroundColor({ tabId, color })
  await chrome.action.setBadgeText({ tabId, text })
  setTimeout(() => chrome.action.setBadgeText({ tabId, text: '' }), 4000)
}

chrome.contextMenus.onClicked.addListener(async (info, tab) => {
  if (!tab?.id) return
  try {
    const page = await extractFromTab(tab.id)
    const selection = info.menuItemId === 'save-selection'
    await studioApi('/clipper/page', {
      url: page.url, title: page.title, text: selection ? (info.selectionText || page.selection) : page.text, selection,
    })
    await flash(tab.id, 'OK', '#16a34a')
  } catch (e) {
    console.error(e)
    await flash(tab.id, 'ERR', '#dc2626')
  }
})
