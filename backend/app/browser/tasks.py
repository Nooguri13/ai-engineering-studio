"""Benchmark tasks on the demo sites. Each check grades the final site state and answer, not the agent's path."""
import re

from app.browser.sites import PRODUCTS


def _answer_has(answer: str, value: float) -> bool:
    """True if the answer states this number as a whole number, so 1099 doesn't match "$11,099"."""
    grouped = re.findall(r"(?<![\d.,])\d{1,3}(?:[,\s\u00a0\u202f]\d{3})+(?:\.\d+)?(?![\d,])", answer)
    plain = re.findall(r"\d+(?:\.\d+)?", answer)
    return any(float(re.sub(r"[,\s\u00a0\u202f]", "", n)) == value for n in grouped + plain)


def _norm(s: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", s.lower()).split())


def _order(st: dict) -> dict | None:
    orders = st["shop.demo"].get("orders", [])
    return orders[-1] if len(orders) == 1 else None


def _check_cheapest(st, answer):
    cart = st["shop.demo"].get("cart", {})
    return cart == {"bassline": 1}, f"cart: {cart or 'empty'}"


def _check_buy(st, answer):
    o = _order(st)
    ok = bool(o) and o["items"] == {"aurora-27": 2} and o["shipping"] == "express" \
        and o["name"].lower() == "ada lovelace" and o["email"].lower() == "ada@example.com"
    return ok, f"order: {o}" if o else "no single order placed"


def _check_remove(st, answer):
    o = _order(st)
    ok = bool(o) and o["items"] == {"sleeve-14": 1} and o["shipping"] == "standard" \
        and o["name"].lower() == "alan turing" and o["email"].lower() == "alan@example.com"
    return ok, f"order: {o}" if o else "no single order placed"


def _check_ticket(st, answer):
    t = st["help.demo"].get("tickets", [])
    ok = len(t) == 1 and t[0]["category"] == "Hardware" and _norm(t[0]["subject"]) == "broken hinge" \
        and _norm(t[0]["message"]) == "the left hinge of my nimbus 14 cracked"
    return ok, f"tickets: {t}"


def _check_booking(st, answer):
    b = st["flights.demo"].get("bookings", [])
    ok = len(b) == 1 and b[0]["flight"] == "QA100" and b[0]["from"] == "BOS" and b[0]["to"] == "ORD" \
        and b[0]["date"] == "2027-03-14" and b[0]["passenger"].lower() == "grace hopper"
    return ok, f"bookings: {b}"


TASKS = [
    {"id": "price-lookup", "site": "shop", "start": "https://shop.demo/", "steps": 2,
     "task": "How much does the Nimbus 14 Laptop cost?",
     "check": lambda st, a: (_answer_has(a, 1099), f"answer: {a!r}")},
    {"id": "return-window", "site": "help", "start": "https://help.demo/", "steps": 2,
     "task": "Using the help center, find how many days customers have to return an item.",
     "check": lambda st, a: (_answer_has(a, 30), f"answer: {a!r}")},
    {"id": "cheapest-headphones", "site": "shop", "start": "https://shop.demo/", "steps": 4,
     "task": "Add the cheapest headphones in the shop to the cart (quantity 1).", "check": _check_cheapest},
    {"id": "support-ticket", "site": "help", "start": "https://help.demo/", "steps": 5,
     "task": "Open a support ticket with subject 'Broken hinge', category Hardware and the message "
             "'The left hinge of my Nimbus 14 cracked.'", "check": _check_ticket},
    {"id": "cheapest-flight", "site": "flights", "start": "https://flights.demo/", "steps": 5,
     "task": "What is the price of the cheapest flight from Boston to Denver on 2027-03-14?",
     "check": lambda st, a: (_answer_has(a, 219), f"answer: {a!r}")},
    {"id": "buy-monitors", "site": "shop", "start": "https://shop.demo/", "steps": 8,
     "task": "Buy two Aurora 27 Monitors with express shipping. Name: Ada Lovelace, email: ada@example.com.",
     "check": _check_buy},
    {"id": "fix-cart", "site": "shop", "start": "https://shop.demo/cart", "steps": 6,
     "cart": {"usb-c-cable": 1, "sleeve-14": 1},
     "task": "Remove the USB-C cable from the cart, then check out with standard shipping as Alan Turing, "
             "alan@example.com.", "check": _check_remove},
    {"id": "book-flight", "site": "flights", "start": "https://flights.demo/", "steps": 7,
     "task": "Book the earliest flight from Boston to Chicago on 2027-03-14 for passenger Grace Hopper.",
     "check": _check_booking},
]
BY_ID = {t["id"]: t for t in TASKS}
assert all(i in PRODUCTS for t in TASKS for i in t.get("cart", {}))


def public(t: dict) -> dict:
    return {k: t[k] for k in ("id", "site", "start", "task", "steps")}
