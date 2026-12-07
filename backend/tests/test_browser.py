import json
import re
from types import SimpleNamespace

import app.browser.agent as ag
import pytest
from app.browser.sites import DemoWeb, flights_for
from app.browser.tasks import BY_ID
from app.main import app
from fastapi.testclient import TestClient

client = TestClient(app)


def find(prompt: str, pattern: str) -> int:
    for line in prompt.splitlines():
        if re.search(pattern, line, re.IGNORECASE) and (m := re.match(r"\[(\d+)\]", line)):
            return int(m.group(1))
    raise AssertionError(f"no element matching {pattern!r} in:\n{prompt}")


def scripted(monkeypatch, plan):
    """Replace the LLM with a script; each entry is an action dict or a function of the prompt text."""
    it, prompts = iter(plan), []

    def chat(messages, model, **kw):
        prompts.append(messages[-1]["content"])
        step = next(it)
        act = step(prompts[-1]) if callable(step) else step
        return SimpleNamespace(text=act if isinstance(act, str) else json.dumps(act), cost_usd=0.0, input_tokens=10,
                               output_tokens=5, latency_ms=1.0)
    monkeypatch.setattr(ag, "chat", chat)
    return prompts


BUY = [
    lambda p: {"action": "click", "id": find(p, r'link "Monitors"')},
    lambda p: {"action": "click", "id": find(p, r'link "Aurora 27')},
    lambda p: {"action": "type", "id": find(p, r'"Quantity"'), "text": "2"},
    lambda p: {"action": "click", "id": find(p, r'button "Add to cart"')},
    lambda p: {"action": "click", "id": find(p, r"checkout")},
    lambda p: {"action": "type", "id": find(p, r'"Full name"'), "text": "Ada Lovelace"},
    lambda p: {"action": "type", "id": find(p, r'"Email"'), "text": "ada@example.com"},
    lambda p: {"action": "select", "id": find(p, r'"Shipping"'), "text": "express"},
    lambda p: {"action": "click", "id": find(p, r'button "Place order"')},
    {"thought": "Order page shown", "action": "done", "answer": "Order Q-1001 placed"},
]


def test_sites_state_and_checks():
    web = DemoWeb()
    assert "Nimbus 14" in web.handle("shop.demo", "GET", "/search", "q=nimbus", "").body
    assert web.handle("shop.demo", "POST", "/cart/add", "", "id=bassline&qty=1").location.startswith("/cart")
    assert BY_ID["cheapest-headphones"]["check"](web.state, "")[0]
    r = web.handle("shop.demo", "POST", "/checkout", "", "name=Ada&email=bad&shipping=express")
    assert "valid email" in r.body and not web.state["shop.demo"].get("orders")
    assert next(f["depart"] for f in flights_for("BOS", "ORD", "2027-03-14")) == "06:15"
    assert min(f["price"] for f in flights_for("BOS", "DEN", "2027-03-14")) == 219
    assert "/article/returns" in web.handle("help.demo", "GET", "/search", "q=return+item", "").body
    assert web.handle("shop.demo", "GET", "/nope", "", "").status == 404


def test_url_policy(monkeypatch):
    assert ag.check_url("https://shop.demo/cart")
    for bad in ("file:///etc/passwd", "javascript:alert(1)", "http://169.254.169.254/", "http://localhost:8000/",
                "https://example.com/"):
        with pytest.raises(ag.Blocked):
            ag.check_url(bad)
    monkeypatch.setattr(ag, "get_settings", lambda: SimpleNamespace(browser_allow_internet=True))
    for bad in ("http://127.0.0.1/", "http://10.0.0.5/", "http://[::1]/", "http://localhost/"):
        with pytest.raises(ag.Blocked, match="public"):
            ag.check_url(bad)


def test_open_web_fetch_pins_address_and_checks_redirects(monkeypatch):
    import http.server
    import threading

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/same":
                self.send_response(302)
                self.send_header("Location", "/ok")
                self.end_headers()
                return
            if self.path == "/hop":
                self.send_response(302)
                self.send_header("Location", f"http://internal.test:{port}/secret")
                self.end_headers()
                return
            body = f"host={self.headers['Host']} cookie={self.headers.get('Cookie')}".encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if self.path == "/form":
                self.send_response(307)
                self.send_header("Location", "/echo")
                self.send_header("Content-Security-Policy", "script-src 'none'")
                self.end_headers()
                return
            data = self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"got " + data)

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def resolve(host):  # "public.test" stands in for a public host; everything else is private
        if host != "public.test":
            raise ag.Blocked(f"{host} doesn't resolve to a public address")
        return "127.0.0.1"

    monkeypatch.setattr(ag, "_resolve_public", resolve)
    try:
        _, status, _, body = ag.fetch_public("GET", f"http://public.test:{port}/ok", {"Cookie": "a=1"}, None)
        assert status == 200 and body == f"host=public.test:{port} cookie=a=1".encode()
        final, status, _, body = ag.fetch_public("GET", f"http://public.test:{port}/same", {"Cookie": "a=1"}, None)
        assert final.endswith("/ok") and body.endswith(b"cookie=None")
        _, status, headers, _ = ag.fetch_public("GET", f"http://public.test:{port}/same", {}, None, follow=lambda s, m: False)
        assert status == 302 and headers["location"] == "/ok"
        final, status, _, body = ag.fetch_public("POST", f"http://public.test:{port}/form", {}, b"q=1",
                                                 follow=ag._follow_doc)
        assert final.endswith("/echo") and body == b"got q=1"
        with pytest.raises(ag.Blocked, match="internal.test"):  # redirect hops are checked too
            ag.fetch_public("GET", f"http://public.test:{port}/hop", {"Authorization": "x"}, None)
        with pytest.raises(ag.Blocked, match="internal.test"):
            ag.fetch_public("GET", f"http://public.test:{port}/hop", {}, None)
    finally:
        srv.shutdown()


def test_parse_action():
    els = {1: {"id": 1, "tag": "input", "type": "date"}, 3: {"id": 3, "tag": "a"}}
    assert ag.parse_action('Sure: {"action": "click", "id": "3"} ok', els)["id"] == 3
    assert ag.parse_action('{"action": "type", "id": 1, "text": 2027}', els)["text"] == "2027"
    with pytest.raises(ValueError, match="not a text box"):
        ag.parse_action('{"action": "type", "id": 3, "text": "x"}', els)
    with pytest.raises(ValueError, match="not a dropdown"):
        ag.parse_action('{"action": "select", "id": 1, "text": "x"}', els)
    for bad, msg in [("click 3", "no JSON"), ('{"action": "fly"}', "one of"), ('{"action": "click", "id": 9}', "isn't on"),
                     ('{"action": "type", "id": 1}', "needs"), ('{"action": "goto"}', "url"), ("{oops", "invalid JSON")]:
        with pytest.raises(ValueError, match=msg):
            ag.parse_action(bad, els)


def test_agent_completes_checkout(monkeypatch):
    prompts = scripted(monkeypatch, BUY)
    t = BY_ID["buy-monitors"]
    res = ag.run_task(t["task"], t["start"], "x", 12)
    assert res["status"] == "done" and t["check"](res["state"], res["answer"])[0]
    assert res["final_url"] == "https://shop.demo/order/Q-1001" and res["usage"]["calls"] == 10
    assert res["steps"][4]["url"] == "https://shop.demo/cart?added=aurora-27"  # POST then redirect shows the GET URL
    assert res["steps"][0]["screenshot"] and res["steps"][0]["target"] == "Monitors"
    assert "1. click [" in prompts[1] and "Elements:" in prompts[0]


def test_agent_recovers_and_stops(monkeypatch):
    scripted(monkeypatch, ["no idea", {"action": "click", "id": 999}, {"action": "goto", "url": "http://10.0.0.1/"}])
    res = ag.run_task("anything", "https://help.demo/", "x", 10, screenshots=False)
    assert res["status"] == "errors" and len(res["steps"]) == 3
    assert "outside the demo sites" in res["steps"][2]["error"]
    scripted(monkeypatch, [lambda p: {"action": "click", "id": find(p, r'link "Contact support"')}] * 5)
    res = ag.run_task("loop", "https://help.demo/", "x", 10, screenshots=False)
    assert res["status"] == "stuck" and len(res["steps"]) == 3


def test_agent_follows_new_tab_and_honours_stop(monkeypatch):
    scripted(monkeypatch, [lambda p: {"action": "click", "id": find(p, r'link "Help center"')},
                           {"action": "done", "answer": "ok"}])
    res = ag.run_task("open help", "https://shop.demo/", "x", 5, screenshots=False)
    assert res["final_url"] == "https://help.demo/" and res["steps"][1]["url"] == "https://help.demo/"
    scripted(monkeypatch, [lambda p: {"action": "click", "id": find(p, r'link "Help center"')}, {"action": "back"},
                           {"action": "done", "answer": "ok"}])
    res = ag.run_task("open help and come back", "https://shop.demo/", "x", 5, screenshots=False)
    assert res["final_url"] == "https://shop.demo/" and res["steps"][2]["url"] == "https://shop.demo/"
    scripted(monkeypatch, [lambda p: {"action": "click", "id": find(p, r'link "Help center"')},
                           lambda p: {"action": "click", "id": find(p, r'link "Contact support"')},
                           {"action": "back"}, {"action": "back"}, {"action": "done", "answer": "ok"}])
    res = ag.run_task("browse help, come back", "https://shop.demo/", "x", 6, screenshots=False)
    assert [s["url"] for s in res["steps"]][2:] == ["https://help.demo/contact", "https://help.demo/", "https://shop.demo/"]
    stop = {"now": False}

    def chat(messages, model, **kw):
        stop["now"] = True  # Stop arrives while the model is thinking
        return SimpleNamespace(text='{"action": "click", "id": 1}', cost_usd=0.0, input_tokens=1, output_tokens=1,
                               latency_ms=1.0)
    monkeypatch.setattr(ag, "chat", chat)
    res = ag.run_task("x", "https://help.demo/", "x", 5, screenshots=False, should_stop=lambda: stop["now"])
    assert res["status"] == "cancelled" and res["steps"] == [] and res["final_url"] == "https://help.demo/"


def test_graders_need_the_exact_result():
    price, ret, flight = (BY_ID[k]["check"] for k in ("price-lookup", "return-window", "cheapest-flight"))
    assert price({}, "It costs $1,099.00")[0] and not price({}, "$11,099")[0]
    assert price({}, "USD 1 099")[0] and price({}, "1\u202f099 $")[0] and not price({}, "$11 099")[0]
    assert ret({}, "30 days")[0] and not ret({}, "130 days")[0] and not ret({}, "1,030 days")[0]
    assert not flight({}, "$1,219")[0] and flight({}, "$219 2027-03-14")[0]
    assert flight({}, "$219 on 2027-03-14")[0] and not flight({}, "$2,190")[0]
    order = {"items": {"sleeve-14": 1}, "shipping": "standard", "name": "Alan Turing", "email": "bob@example.com"}
    assert not BY_ID["fix-cart"]["check"]({"shop.demo": {"orders": [order]}}, "")[0]
    assert BY_ID["fix-cart"]["check"]({"shop.demo": {"orders": [order | {"email": "alan@example.com"}]}}, "")[0]
    ticket = {"category": "Hardware", "subject": "Broken hinge", "message": "The left hinge of my Nimbus 14 cracked."}
    check = BY_ID["support-ticket"]["check"]
    assert check({"help.demo": {"tickets": [ticket]}}, "")[0]
    assert not check({"help.demo": {"tickets": [ticket | {"subject": "Hinge"}]}}, "")[0]
    assert not check({"help.demo": {"tickets": [ticket | {"message": "help"}]}}, "")[0]


def _events(resp):
    return [(m.group(1), json.loads(m.group(2))) for m in re.finditer(r"event: (\w+)\ndata: (.*)\n", resp.text)]


def test_api(monkeypatch):
    info = client.get("/api/browser/info").json()
    assert len(info["tasks"]) == 8 and "https://shop.demo/" in info["sites"] and info["allow_internet"] is False
    assert client.post("/api/browser/run", json={"preset": "nope"}).status_code == 404
    assert client.post("/api/browser/run", json={"task": "x", "start_url": "http://127.0.0.1/"}).status_code == 400
    assert client.post("/api/browser/run", json={"task": "x", "model": "echo:extractive"}).status_code == 400
    monkeypatch.setattr("app.routers.browser._model", lambda m: "local:test")
    scripted(monkeypatch, [lambda p: {"action": "click", "id": find(p, r'"Remove USB-C')},
                           lambda p: {"action": "click", "id": find(p, r"checkout")},
                           lambda p: {"action": "type", "id": find(p, r'"Full name"'), "text": "Alan Turing"},
                           lambda p: {"action": "type", "id": find(p, r'"Email"'), "text": "alan@example.com"},
                           lambda p: {"action": "click", "id": find(p, r'"Place order"')},
                           {"action": "done", "answer": "done"}])
    ev = _events(client.post("/api/browser/run", json={"preset": "fix-cart"}))
    assert [e for e, _ in ev].count("step") == 6 and ev[-1][0] == "done"
    assert ev[-1][1]["success"] is True and ev[-1][1]["steps"] == 6
    assert client.get("/api/browser/runs").json()["runs"][0]["preset"] == "fix-cart"
    scripted(monkeypatch, [{"action": "done", "answer": "It costs $1,099."}])
    ev = _events(client.post("/api/browser/benchmark", json={"tasks": ["price-lookup"]}))
    assert ev[0][1]["success"] and ev[-1] == ("done", ev[-1][1]) and ev[-1][1]["success_rate"] == 1.0
    assert ag.SLOTS.acquire(blocking=False) and ag.SLOTS.acquire(blocking=False)
    try:
        assert client.post("/api/browser/run", json={"preset": "fix-cart"}).status_code == 429
    finally:
        ag.SLOTS.release()
        ag.SLOTS.release()
