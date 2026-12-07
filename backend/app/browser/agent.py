"""A Playwright browser agent: observe the page, let an LLM pick one action, execute it, repeat.

Each run gets a fresh headless Chromium context. Requests to the demo origins (*.demo) are answered in-process;
everything else is blocked unless BROWSER_ALLOW_INTERNET is on, and even then only public IP addresses are reachable.
"""
import base64
import contextlib
import ipaddress
import json
import re
import socket
import threading
import time
from collections.abc import Callable
from urllib.parse import urljoin, urlsplit, urlunsplit

import httpx

from app.browser.sites import SITES, DemoWeb
from app.config import get_settings
from app.providers.llm import chat

ACTIONS = ("click", "type", "select", "goto", "back", "done")
MAX_ELEMENTS = 60
MAX_TEXT = 1800
SLOTS = threading.BoundedSemaphore(2)  # each run holds a Chromium process (~150 MB)

SYSTEM = """You control a web browser to complete a task. Each turn you see the current page: its URL, its \
interactive elements as [id] lines, and its text. Reply with ONE JSON object and nothing else, for example:
{"thought": "Search for the product", "action": "type", "id": 3, "text": "nimbus", "submit": true}
{"thought": "Open the product page", "action": "click", "id": 7}
{"thought": "Pick express shipping", "action": "select", "id": 5, "text": "Express"}
{"thought": "Go to the cart", "action": "goto", "url": "https://shop.demo/cart"}
{"thought": "The page shows the answer", "action": "done", "answer": "$1,099"}
Rules: use only ids listed on the current page. Fill every form field before pressing its button. \
"submit": true presses Enter after typing. Finish with "done" as soon as the task is complete; put the requested \
fact (or a one-line summary of what you did) in "answer"."""

OBSERVE_JS = """() => {
  document.querySelectorAll('[data-aid]').forEach(e => e.removeAttribute('data-aid'))
  const out = []
  const clean = s => (s || '').replace(/\\s+/g, ' ').trim().slice(0, 80)
  for (const el of document.querySelectorAll('a[href],button,input,select,textarea,[role=button]')) {
    const r = el.getBoundingClientRect(), st = getComputedStyle(el)
    if (el.type === 'hidden' || !r.width || !r.height || st.visibility === 'hidden' || st.display === 'none') continue
    const id = out.length + 1
    el.setAttribute('data-aid', id)
    const tag = el.tagName.toLowerCase()
    const label = clean(el.labels && el.labels[0] ? el.labels[0].innerText : '')
    const d = {id, tag, label: label || clean(el.innerText || el.getAttribute('aria-label') || el.placeholder || el.name)}
    if (tag === 'input' || tag === 'textarea') Object.assign(d, {type: el.type, value: el.value})
    if (tag === 'select') Object.assign(d, {options: [...el.options].map(o => clean(o.text)),
                                            value: clean(el.options[el.selectedIndex]?.text)})
    if (tag === 'a') d.href = el.getAttribute('href')
    out.push(d)
    if (out.length >= MAX_ELEMENTS) break
  }
  return {elements: out, text: (document.body ? document.body.innerText : '').slice(0, MAX_TEXT)}
}""".replace("MAX_ELEMENTS", str(MAX_ELEMENTS)).replace("MAX_TEXT", str(MAX_TEXT))


class Blocked(Exception):
    pass


def _resolve_public(host: str) -> str:
    """Return an address to connect to, or raise Blocked unless every address the host resolves to is public."""
    try:
        infos = socket.getaddrinfo(host, None)
    except OSError:
        raise Blocked(f"{host} doesn't resolve") from None
    ips = [i[4][0] for i in infos]
    if not ips or not all(ipaddress.ip_address(ip).is_global for ip in ips):
        raise Blocked(f"{host} doesn't resolve to a public address")
    return ips[0]


def _public(host: str) -> bool:
    try:
        _resolve_public(host)
    except Blocked:
        return False
    return True


MAX_BODY = 10 * 2**20
_DROP_REQ = {"host", "connection", "content-length", "transfer-encoding", "accept-encoding", "keep-alive", "upgrade",
             "proxy-connection"}
_DROP_RES = {"content-encoding", "content-length", "transfer-encoding", "connection", "keep-alive"}


def fetch_public(method: str, url: str, headers: dict, body: bytes | None,
                 follow: bool = True) -> tuple[str, int, dict, bytes]:
    """Fetch a public URL for Chromium. Each hop connects to the address that was checked (so DNS can't
    change between check and connect). With follow, redirects are followed here so every hop is checked too;
    later hops get no cookies, because Chromium's cookies were chosen for the first URL's path."""
    with httpx.Client(timeout=15, follow_redirects=False, trust_env=False) as client:
        for _ in range(6):
            parts = urlsplit(url)
            if parts.scheme not in ("http", "https") or not parts.hostname:
                raise Blocked(f"Only http(s) URLs are allowed: {url[:80]}")
            ip = _resolve_public(parts.hostname)
            netloc = (f"[{ip}]" if ":" in ip else ip) + (f":{parts.port}" if parts.port else "")
            h = {k: v for k, v in headers.items() if k.lower() not in _DROP_REQ and not k.startswith(":")}
            h["host"] = parts.netloc.rsplit("@", 1)[-1]
            ext = {"sni_hostname": parts.hostname} if parts.scheme == "https" else {}
            target = urlunsplit((parts.scheme, netloc, parts.path or "/", parts.query, ""))
            with client.stream(method, target, headers=h, content=body, extensions=ext) as r:
                loc = r.headers.get("location")
                if r.status_code in (301, 302, 303, 307, 308) and loc and follow:
                    nxt = urljoin(url, loc)
                    headers = {k: v for k, v in headers.items() if k.lower() not in ("cookie", "authorization")}
                    if r.status_code == 303 or (r.status_code in (301, 302) and method == "POST"):
                        method, body = "GET", None
                    url = nxt
                    continue
                chunks, size = [], 0
                for c in r.iter_bytes():
                    size += len(c)
                    if size > MAX_BODY:
                        raise Blocked("response larger than 10 MB")
                    chunks.append(c)
                out: dict[str, str] = {}
                for k, v in r.headers.multi_items():
                    if k.lower() not in _DROP_RES:
                        out[k] = f"{out[k]}\n{v}" if k in out else v
                return url, r.status_code, out, b"".join(chunks)
    raise Blocked("too many redirects")


def check_url(url: str) -> str:
    """Raise Blocked unless the agent may open this URL."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise Blocked(f"Only http(s) URLs are allowed: {url[:80]}")
    if parts.hostname in SITES:
        return url
    if not get_settings().browser_allow_internet:
        raise Blocked(f"{parts.hostname} is outside the demo sites; set BROWSER_ALLOW_INTERNET=true to browse the web")
    _resolve_public(parts.hostname)
    return url


def describe(el: dict) -> str:
    kind = {"a": "link", "textarea": "text area"}.get(el["tag"], el["tag"])
    if el["tag"] == "input":
        kind = "button" if el.get("type") in ("submit", "button") else f'input[{el.get("type", "text")}]'
    s = f'[{el["id"]}] {kind} "{el["label"]}"'
    if el["tag"] == "select":
        s += f' options: {" | ".join(el["options"][:12])}; selected: {el.get("value")}'
    elif "value" in el and el.get("type") not in ("submit", "button"):
        s += f' value="{el["value"]}"'
    if el.get("href"):
        s += f' -> {el["href"][:60]}'
    return s


def prompt(task: str, history: list[str], url: str, title: str, obs: dict) -> list[dict]:
    els = "\n".join(describe(e) for e in obs["elements"]) or "(none)"
    past = "\n".join(history[-8:]) or "(none yet)"
    user = (f"Task: {task}\n\nPrevious steps:\n{past}\n\nCurrent page: {title} | {url}\nElements:\n{els}\n\n"
            f"Page text:\n{obs['text']}\n\nNext action as JSON:")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def parse_action(text: str, elements: dict[int, dict]) -> dict:
    """Pull the first JSON object out of the reply and check it is a usable action; raises ValueError."""
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in the reply")
    try:
        act, _ = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError as e:
        raise ValueError(f"invalid JSON: {e.msg}") from e
    if not isinstance(act, dict) or act.get("action") not in ACTIONS:
        raise ValueError(f"action must be one of {', '.join(ACTIONS)}")
    if act["action"] in ("click", "type", "select"):
        try:
            act["id"] = int(act.get("id"))
        except (TypeError, ValueError):
            raise ValueError(f"'{act['action']}' needs an element id") from None
        el = elements.get(act["id"])
        if el is None:
            raise ValueError(f"element [{act['id']}] isn't on this page")
        typable = el["tag"] == "textarea" or el["tag"] == "input" and el.get("type") not in ("submit", "button")
        if act["action"] == "type" and not typable:
            raise ValueError(f"[{act['id']}] is not a text box; type into an input")
        if act["action"] == "select" and el["tag"] != "select":
            raise ValueError(f"[{act['id']}] is not a dropdown; select needs a select element")
        if act["action"] in ("type", "select") and not isinstance(act.get("text"), (str, int, float)):
            raise ValueError(f"'{act['action']}' needs \"text\"")
        if "text" in act:
            act["text"] = str(act["text"])
    if act["action"] == "goto" and not isinstance(act.get("url"), str):
        raise ValueError("'goto' needs \"url\"")
    return act


def short(act: dict) -> str:
    a = act["action"]
    if a == "type":
        return f'type "{act["text"]}" into [{act["id"]}]' + (" and press Enter" if act.get("submit") else "")
    if a == "select":
        return f'select "{act["text"]}" in [{act["id"]}]'
    if a == "click":
        return f"click [{act['id']}]"
    if a == "goto":
        return f"go to {act['url']}"
    return "go back" if a == "back" else f"done: {act.get('answer', '')}"


def _execute(page, act: dict, label: str) -> str:
    a = act["action"]
    loc = page.locator(f'[data-aid="{act.get("id")}"]')
    if a == "click":
        loc.click(timeout=4000)
    elif a == "type":
        loc.fill(act["text"], timeout=4000)
        if act.get("submit"):
            loc.press("Enter", timeout=4000)
    elif a == "select":
        options = loc.evaluate("el => [...el.options].map(o => [o.value, o.text.trim()])")
        want = act["text"].strip().lower()
        hit = next((v for v, t in options if want in (v.lower(), t.lower())), None) or \
            next((v for v, t in options if want and want in t.lower()), None)
        if hit is None:
            raise ValueError(f'no option matching "{act["text"]}"')
        loc.select_option(value=hit, timeout=4000)
    elif a == "goto":
        page.goto(check_url(act["url"]), timeout=15000)
    elif a == "back":
        page.go_back(timeout=8000)
    _settle(page)
    return f"{short(act)} ({label})" if label else short(act)


def _settle(page) -> None:
    """Clicks and Enter start navigations asynchronously; give them a moment to begin, then wait for the DOM."""
    page.wait_for_timeout(250)
    with contextlib.suppress(Exception):  # slow third-party pages: observe whatever has loaded
        page.wait_for_load_state("domcontentloaded", timeout=8000)


def _observe(page) -> dict:
    for attempt in range(3):
        try:
            return page.evaluate(OBSERVE_JS)
        except Exception as e:
            if "context was destroyed" not in str(e) or attempt == 2:
                raise
            _settle(page)
    raise AssertionError("unreachable")


def _shot(page, target: int | None = None) -> str:
    if target is not None:
        page.evaluate("id => { const e = document.querySelector(`[data-aid=\"${id}\"]`); if (e) "
                      "{ e.style.outline = '3px solid #ef4444'; e.style.outlineOffset = '2px' } }", target)
    img = page.screenshot(type="jpeg", quality=55)
    if target is not None:
        page.evaluate("id => { const e = document.querySelector(`[data-aid=\"${id}\"]`); if (e) e.style.outline = '' }",
                      target)
    return base64.b64encode(img).decode()


def _route(web: DemoWeb, internet: bool):
    def handle(route):
        req = route.request
        parts = urlsplit(req.url)
        host = parts.hostname or ""
        if host in SITES:
            res = web.handle(host, req.method, parts.path, parts.query, req.post_data or "")
            if res.location:
                # Chromium doesn't re-route the target of a fulfilled redirect, so serve the target page directly
                # and fix the address bar, as Post/Redirect/Get would.
                to = urlsplit(urljoin(req.url, res.location))
                res = web.handle(host, "GET", to.path, to.query, "")
                res.body += f"<script>history.replaceState(null, '', {json.dumps(to.path + ('?' + to.query if to.query else ''))})</script>"
            return route.fulfill(status=res.status, content_type="text/html; charset=utf-8", body=res.body)
        if not internet:
            return route.abort("blockedbyclient")
        doc = req.resource_type == "document"
        try:
            _, status, headers, body = fetch_public(req.method, req.url, req.all_headers(), req.post_data_buffer,
                                                    follow=not doc)
        except (Blocked, httpx.HTTPError):
            return route.abort("blockedbyclient")
        loc = next((v for k, v in headers.items() if k.lower() == "location"), None)
        if doc and 300 <= status < 400 and loc:
            if status in (307, 308) and req.method not in ("GET", "HEAD"):
                # Replaying the form body would need this proxy to follow the redirect and serve the result
                # under the wrong origin, so say so instead of silently dropping the submission.
                return route.fulfill(status=502, content_type="text/html",
                                     body="<h1>Unsupported redirect</h1><p>The site answered this form submission "
                                          "with a 307/308 redirect, which the agent's open-web mode can't replay.</p>")
            # Chromium would follow a fulfilled redirect without routing it, so redirect from the page instead:
            # the new navigation is routed and checked, and its address and relative URLs are right.
            to = json.dumps(urljoin(req.url, loc)).replace("<", "\\u003c")
            # Keep cookies and the referrer policy; drop the rest (e.g. a CSP that would block the script).
            headers = {k: v for k, v in headers.items() if k.lower() in ("set-cookie", "referrer-policy")}
            return route.fulfill(status=200, headers=headers, content_type="text/html",
                                 body=f"<script>location.replace({to})</script>")
        return route.fulfill(status=status, headers=headers, body=body)
    return handle


def _ws_block(ws) -> None:
    # Chromium would resolve the host itself, so a WebSocket can't be pinned to a checked address.
    ws.close(code=1008, reason="blocked")


def run_task(task: str, start_url: str, model: str, max_steps: int = 10, cart: dict | None = None,
             on_step: Callable[[dict], None] = lambda s: None, should_stop: Callable[[], bool] = lambda: False,
             screenshots: bool = True) -> dict:
    """Run one task. Returns the final answer, the demo-site state for grading, the step log and usage."""
    from playwright.sync_api import sync_playwright

    check_url(start_url)
    web = DemoWeb()
    if cart:
        web.state["shop.demo"]["cart"] = dict(cart)
    internet = get_settings().browser_allow_internet
    steps, history, usage = [], [], {"calls": 0, "cost_usd": 0.0, "input_tokens": 0, "output_tokens": 0}
    answer, status, t0 = "", "max_steps", time.perf_counter()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(args=["--disable-dev-shm-usage"])
        try:
            ctx = browser.new_context(viewport={"width": 1000, "height": 700}, service_workers="block",
                                      accept_downloads=False, java_script_enabled=True)
            ctx.route("**/*", _route(web, internet))
            ctx.route_web_socket(re.compile(".*"), _ws_block)
            page = ctx.new_page()
            page.goto(start_url, timeout=15000)
            fails = 0
            for i in range(1, max_steps + 1):
                if should_stop():
                    status = "cancelled"
                    break
                obs = _observe(page)
                url, title = page.url, page.title()
                res = chat(prompt(task, history, url, title, obs), model, temperature=0.0, max_tokens=200,
                           feature="browser_agent")
                usage["calls"] += 1
                usage["cost_usd"] += res.cost_usd
                usage["input_tokens"] += res.input_tokens
                usage["output_tokens"] += res.output_tokens
                if should_stop():
                    status = "cancelled"
                    break
                step = {"step": i, "url": url, "title": title, "raw": res.text[:600], "ms": round(res.latency_ms)}
                try:
                    act = parse_action(res.text, {e["id"]: e for e in obs["elements"]})
                except ValueError as e:
                    fails += 1
                    step |= {"error": f"Unusable reply: {e}", "screenshot": _shot(page) if screenshots else None}
                    history.append(f"{i}. (invalid reply: {e})")
                else:
                    step |= {"thought": str(act.get("thought", ""))[:300], "action": act, "summary": short(act)}
                    target = act.get("id") if act["action"] in ("click", "type", "select") else None
                    label = next((e["label"] for e in obs["elements"] if e["id"] == target), "")
                    step["target"] = label
                    step["screenshot"] = _shot(page, target) if screenshots else None
                    if act["action"] == "done":
                        answer, status = str(act.get("answer", ""))[:500], "done"
                        steps.append(step)
                        on_step(step)
                        break
                    try:
                        if act["action"] == "back" and len(ctx.pages) > 1 and not page.evaluate("navigation.canGoBack"):
                            page.close()  # nothing to go back to in this tab: return to the tab that opened it
                            page = ctx.pages[-1]
                            did = "back (closed the tab)"
                        else:
                            did = _execute(page, act, label)
                            if page is not ctx.pages[-1]:  # the action opened a tab: continue there, as a person would
                                page = ctx.pages[-1]
                                _settle(page)
                        history.append(f"{i}. {did} -> now at {page.url}")
                        fails = 0
                    except Exception as e:  # noqa: BLE001  (the agent sees the error and can recover)
                        fails += 1
                        msg = str(e).splitlines()[0][:200]
                        step["error"] = msg
                        history.append(f"{i}. {short(act)} FAILED: {msg}")
                    if len(history) >= 3 and history[-1].split(". ", 1)[1] == history[-2].split(". ", 1)[1] \
                            == history[-3].split(". ", 1)[1]:
                        step["error"] = "Repeated the same action three times; stopping"
                        status = "stuck"
                steps.append(step)
                on_step(step)
                if status == "stuck":
                    break
                if fails >= 3:
                    status = "errors"
                    break
            final = _shot(page) if screenshots else None
            final_url = page.url
        finally:
            browser.close()
    usage["cost_usd"] = round(usage["cost_usd"], 6)
    return {"answer": answer, "status": status, "steps": steps, "state": web.state, "final_url": final_url,
            "final_screenshot": final, "seconds": round(time.perf_counter() - t0, 1), "usage": usage}
