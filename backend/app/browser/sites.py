"""Three small offline demo websites (shop, help center, flights) that the browser agent can use.

They are served inside the agent's own browser through Playwright request routing, at fake origins such as
https://shop.demo, so runs need no network, are deterministic, and each run gets fresh state a checker can grade.
"""
import hashlib
import html
from dataclasses import dataclass, field
from urllib.parse import parse_qs, quote, urlencode

CSS = """body{font-family:system-ui,sans-serif;margin:0;color:#1e293b;background:#f8fafc}
header{background:#0f172a;color:#fff;padding:12px 24px;display:flex;gap:18px;align-items:center}
header a{color:#cbd5e1;text-decoration:none}header b{font-size:18px;margin-right:12px}
main{max-width:900px;margin:20px auto;padding:0 24px}.card{background:#fff;border:1px solid #e2e8f0;border-radius:8px;
padding:14px;margin:10px 0}.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}
.price{font-weight:700;color:#047857}button,.btn{background:#4f46e5;color:#fff;border:0;border-radius:6px;padding:7px 14px;
cursor:pointer;text-decoration:none;display:inline-block}input,select,textarea{padding:6px;border:1px solid #cbd5e1;
border-radius:6px;margin:4px 0 10px}label{display:block;font-size:14px}table{border-collapse:collapse;width:100%}
td,th{border-bottom:1px solid #e2e8f0;padding:8px;text-align:left}.ok{background:#ecfdf5;border-color:#6ee7b7}
.err{background:#fef2f2;border-color:#fca5a5}"""

e = html.escape


def page(site: str, title: str, nav: list[tuple[str, str]], body: str) -> str:
    links = "".join(f'<a href="{h}">{e(t)}</a>' for t, h in nav)
    return (f"<!doctype html><html><head><meta charset=utf-8><title>{e(title)} · {e(site)}</title>"
            f"<style>{CSS}</style></head><body><header><b>{e(site)}</b>{links}</header><main>{body}</main></body></html>")


@dataclass
class Response:
    body: str = ""
    status: int = 200
    location: str | None = None


def redirect(to: str) -> Response:
    return Response(status=303, location=to)


# ---------------------------------------------------------------- shop.demo
PRODUCTS = {p[0]: dict(zip(("id", "name", "category", "price", "rating", "blurb"), p)) for p in [
    ("vertex-16", "Vertex 16 Pro Laptop", "laptops", 1899, 4.8, "16-inch workstation, 32 GB RAM, 1 TB SSD."),
    ("nimbus-14", "Nimbus 14 Laptop", "laptops", 1099, 4.6, "14-inch ultrabook, 16 GB RAM, 18-hour battery."),
    ("airlite-13", "AirLite 13 Laptop", "laptops", 849, 4.2, "13-inch, 1.1 kg, great for students."),
    ("studio-x", "Studio X Headphones", "headphones", 349, 4.9, "Reference-grade wired studio headphones."),
    ("pulse-anc", "Pulse ANC Headphones", "headphones", 199, 4.7, "Wireless with active noise cancelling."),
    ("bassline", "Bassline Over-Ear Headphones", "headphones", 59, 3.9, "Wired over-ear headphones, folding design."),
    ("echo-buds", "Echo Buds", "headphones", 79, 4.4, "True wireless earbuds with charging case."),
    ("aurora-32", "Aurora 32 Monitor", "monitors", 479, 4.5, "32-inch 4K IPS monitor."),
    ("aurora-27", "Aurora 27 Monitor", "monitors", 329, 4.6, "27-inch 1440p 165 Hz monitor."),
    ("usb-c-cable", "USB-C Cable (2 m)", "accessories", 15, 4.3, "100 W braided USB-C to USB-C cable."),
    ("sleeve-14", "Laptop Sleeve 14in", "accessories", 29, 4.1, "Padded felt sleeve for 13-14 inch laptops."),
]}
CATEGORIES = ["laptops", "headphones", "monitors", "accessories"]
SHIPPING = {"standard": ("Standard (3-5 days, free)", 0), "express": ("Express (next day, $19)", 19)}


def _money(v: float) -> str:
    return f"${v:,.0f}" if v == int(v) else f"${v:,.2f}"


def _product_cards(items) -> str:
    return '<div class="grid">' + "".join(
        f'<div class="card"><a href="/product/{p["id"]}">{e(p["name"])}</a><div class="price">{_money(p["price"])}</div>'
        f'<small>★ {p["rating"]}</small></div>' for p in items) + "</div>" if items else "<p>No products found.</p>"


def shop(st: dict, method: str, path: str, q: dict, form: dict) -> Response:
    cart: dict = st.setdefault("cart", {})
    nav = [("Home", "/"), *[(c.title(), f"/category/{c}") for c in CATEGORIES], (f"Cart ({sum(cart.values())})", "/cart")]
    out = lambda title, body: Response(page("Quill Shop", title, nav, body))
    search = ('<form action="/search"><label for=q>Search products</label><input id=q name=q placeholder="Search">'
              ' <button>Search</button></form>')
    parts = path.strip("/").split("/")
    if path == "/":
        featured = sorted(PRODUCTS.values(), key=lambda p: -p["rating"])[:6]
        return out("Home", f"<h1>Welcome to Quill Shop</h1>{search}<h2>Featured</h2>{_product_cards(featured)}"
                   '<p class=muted>Questions? <a href="https://help.demo/" target="_blank">Help center</a></p>')
    if parts[0] == "search":
        term = q.get("q", "").strip().lower()
        hits = [p for p in PRODUCTS.values() if term and (term in p["name"].lower() or term in p["category"])]
        return out("Search", f"{search}<h1>Results for “{e(term)}”</h1>{_product_cards(hits)}")
    if parts[0] == "category" and len(parts) == 2 and parts[1] in CATEGORIES:
        items = [p for p in PRODUCTS.values() if p["category"] == parts[1]]
        sort = q.get("sort", "featured")
        items.sort(key=(lambda p: p["price"]) if sort == "price" else (lambda p: -p["rating"]))
        links = (f'Sort: <a href="/category/{parts[1]}?sort=featured">Featured</a> · '
                 f'<a href="/category/{parts[1]}?sort=price">Price: low to high</a>')
        return out(parts[1].title(), f"<h1>{parts[1].title()}</h1><p>{links}</p>{_product_cards(items)}")
    if parts[0] == "product" and len(parts) == 2 and parts[1] in PRODUCTS:
        p = PRODUCTS[parts[1]]
        return out(p["name"], f'<h1>{e(p["name"])}</h1><p class="price">{_money(p["price"])}</p><p>{e(p["blurb"])}</p>'
                   f'<form method=post action="/cart/add"><input type=hidden name=id value="{p["id"]}">'
                   f'<label for=qty>Quantity</label><input id=qty name=qty type=number min=1 max=9 value=1> '
                   f'<button>Add to cart</button></form>')
    if path == "/cart/add" and method == "POST" and form.get("id") in PRODUCTS:
        try:
            qty = max(1, min(9, int(form.get("qty") or 1)))
        except ValueError:
            qty = 1
        cart[form["id"]] = cart.get(form["id"], 0) + qty
        return redirect("/cart?added=" + quote(form["id"]))
    if path == "/cart/remove" and method == "POST":
        cart.pop(form.get("id", ""), None)
        return redirect("/cart")
    if path == "/cart":
        note = f'<div class="card ok">Added {e(PRODUCTS[q["added"]]["name"])} to your cart.</div>' \
            if q.get("added") in PRODUCTS else ""
        if not cart:
            return out("Cart", f"{note}<h1>Your cart</h1><p>Your cart is empty.</p>")
        rows = "".join(
            f'<tr><td>{e(PRODUCTS[i]["name"])}</td><td>{n}</td><td>{_money(PRODUCTS[i]["price"] * n)}</td><td>'
            f'<form method=post action="/cart/remove"><input type=hidden name=id value="{i}">'
            f'<button>Remove {e(PRODUCTS[i]["name"])}</button></form></td></tr>' for i, n in cart.items())
        total = sum(PRODUCTS[i]["price"] * n for i, n in cart.items())
        return out("Cart", f"{note}<h1>Your cart</h1><table><tr><th>Item</th><th>Qty</th><th>Subtotal</th><th></th></tr>"
                   f'{rows}</table><p>Total: <span class="price">{_money(total)}</span></p>'
                   f'<a class="btn" href="/checkout">Proceed to checkout</a>')
    if path == "/checkout":
        err = ""
        if method == "POST":
            name, email = form.get("name", "").strip(), form.get("email", "").strip()
            ship = form.get("shipping", "")
            if not cart:
                err = "Your cart is empty."
            elif not name or "@" not in email or ship not in SHIPPING:
                err = "Please enter your full name, a valid email and a shipping option."
            else:
                total = sum(PRODUCTS[i]["price"] * n for i, n in cart.items()) + SHIPPING[ship][1]
                order = {"number": f"Q-{1000 + len(st.setdefault('orders', [])) + 1}", "items": dict(cart),
                         "name": name, "email": email, "shipping": ship, "total": total}
                st["orders"].append(order)
                cart.clear()
                return redirect(f"/order/{order['number']}")
        opts = "".join(f'<option value="{k}">{e(v[0])}</option>' for k, v in SHIPPING.items())
        return out("Checkout", (f'<div class="card err">{e(err)}</div>' if err else "") +
                   '<h1>Checkout</h1><form method=post action="/checkout"><label for=name>Full name</label>'
                   '<input id=name name=name><label for=email>Email</label><input id=email name=email type=email>'
                   f'<label for=shipping>Shipping</label><select id=shipping name=shipping>{opts}</select><br>'
                   '<button>Place order</button></form>')
    if parts[0] == "order" and len(parts) == 2:
        o = next((o for o in st.get("orders", []) if o["number"] == parts[1]), None)
        if o:
            items = ", ".join(f"{n} × {PRODUCTS[i]['name']}" for i, n in o["items"].items())
            return out("Order placed", f'<div class="card ok"><h1>Thank you, {e(o["name"])}!</h1>'
                       f'<p>Order <b>{o["number"]}</b>: {e(items)}. Shipping: {SHIPPING[o["shipping"]][0]}. '
                       f'Total charged: {_money(o["total"])}.</p></div>')
    return Response(page("Quill Shop", "Not found", nav, "<h1>Page not found</h1>"), 404)


# ---------------------------------------------------------------- help.demo
ARTICLES = {
    "returns": ("Returns and refunds", ("You can return any item within 30 days of delivery for a full refund. Items "
                "must be unused and in the original packaging. Refunds reach your card within 5 business days.")),
    "shipping": ("Shipping times", ("Standard shipping takes 3-5 business days and is free. Express shipping arrives "
                 "the next business day and costs $19. We ship to the US and Canada.")),
    "warranty": ("Warranty coverage", ("All laptops and monitors include a 2-year limited warranty covering hardware "
                 "defects. Headphones and accessories are covered for 1 year.")),
    "password": ("Resetting your password", ("Click 'Forgot password' on the sign-in page and follow the emailed link. "
                 "The link expires after 60 minutes.")),
}
TICKET_CATEGORIES = ["Billing", "Hardware", "Software", "Shipping", "Other"]


def help_center(st: dict, method: str, path: str, q: dict, form: dict) -> Response:
    nav = [("Help home", "/"), ("Contact support", "/contact")]
    out = lambda title, body: Response(page("Quill Help Center", title, nav, body))
    search = ('<form action="/search"><label for=q>Search help articles</label><input id=q name=q '
              'placeholder="Search help"> <button>Search</button></form>')
    listing = lambda keys: "".join(f'<div class="card"><a href="/article/{k}">{e(ARTICLES[k][0])}</a></div>'
                                   for k in keys) or "<p>No articles found.</p>"
    if path == "/":
        return out("Help", f"<h1>How can we help?</h1>{search}<h2>Popular articles</h2>{listing(ARTICLES)}")
    if path == "/search":
        words = [w for w in q.get("q", "").lower().split() if len(w) > 2]
        keys = [k for k, (t, b) in ARTICLES.items() if any(w in (t + " " + b).lower() for w in words)]
        return out("Search", f"{search}<h1>Results</h1>{listing(keys)}")
    if path.startswith("/article/") and path[9:] in ARTICLES:
        t, b = ARTICLES[path[9:]]
        return out(t, f'<h1>{e(t)}</h1><div class="card"><p>{e(b)}</p></div>')
    if path == "/contact":
        err = ""
        if method == "POST":
            subj, cat, msg = form.get("subject", "").strip(), form.get("category", ""), form.get("message", "").strip()
            if not subj or cat not in TICKET_CATEGORIES or not msg:
                err = "Subject, category and message are all required."
            else:
                t = {"number": f"T-{5000 + len(st.setdefault('tickets', [])) + 1}", "subject": subj, "category": cat,
                     "message": msg}
                st["tickets"].append(t)
                return redirect(f"/ticket/{t['number']}")
        opts = "".join(f"<option>{c}</option>" for c in ["Choose a category", *TICKET_CATEGORIES])
        return out("Contact", (f'<div class="card err">{e(err)}</div>' if err else "") +
                   '<h1>Contact support</h1><form method=post action="/contact"><label for=subject>Subject</label>'
                   f'<input id=subject name=subject><label for=category>Category</label><select id=category '
                   f'name=category>{opts}</select><label for=message>Message</label><textarea id=message name=message '
                   'rows=4 cols=50></textarea><br><button>Submit ticket</button></form>')
    if path.startswith("/ticket/"):
        t = next((t for t in st.get("tickets", []) if t["number"] == path[8:]), None)
        if t:
            return out("Ticket created", f'<div class="card ok"><h1>Ticket {t["number"]} created</h1>'
                       f'<p>Category: {e(t["category"])}. We reply within one business day.</p></div>')
    return Response(page("Quill Help Center", "Not found", nav, "<h1>Page not found</h1>"), 404)


# ---------------------------------------------------------------- flights.demo
CITIES = {"BOS": "Boston", "ORD": "Chicago", "DEN": "Denver", "SFO": "San Francisco", "JFK": "New York"}
FIXED = {("BOS", "ORD"): [("06:15", 189), ("09:40", 149), ("13:05", 129), ("18:30", 219)],
         ("BOS", "DEN"): [("07:00", 259), ("11:20", 219), ("16:45", 239)]}


def flights_for(a: str, b: str, date: str) -> list[dict]:
    times = FIXED.get((a, b))
    if times is None:
        h = hashlib.sha256(f"{a}{b}{date}".encode()).digest()
        times = [(f"{6 + h[i] % 14:02d}:{(h[i + 3] % 4) * 15:02d}", 99 + h[i + 6] % 300) for i in range(3)]
        times.sort()
    return [{"id": f"QA{100 + i}-{a}{b}-{date}", "flight": f"QA{100 + i}", "depart": t, "price": p, "from": a, "to": b,
             "date": date} for i, (t, p) in enumerate(times)]


def flights(st: dict, method: str, path: str, q: dict, form: dict) -> Response:
    nav = [("Search flights", "/"), ("My bookings", "/bookings")]
    out = lambda title, body: Response(page("Quill Air", title, nav, body))
    if path == "/":
        opts = lambda: "".join(f'<option value="{k}">{v} ({k})</option>' for k, v in CITIES.items())
        return out("Search", "<h1>Find a flight</h1><form action=/results><label for=from>From</label>"
                   f"<select id=from name=from>{opts()}</select><label for=to>To</label><select id=to name=to>{opts()}"
                   "</select><label for=date>Date</label><input id=date name=date type=date><br>"
                   "<button>Search flights</button></form>")
    if path == "/results":
        a, b, date = q.get("from", ""), q.get("to", ""), q.get("date", "")
        if a not in CITIES or b not in CITIES or a == b or len(date) != 10:
            return out("Results", '<div class="card err">Choose two different cities and a date.</div>'
                       '<a href="/">Back to search</a>')
        rows = "".join(f'<tr><td>{f["flight"]}</td><td>{f["depart"]}</td><td class="price">${f["price"]}</td><td>'
                       f'<a class="btn" href="/book?{urlencode({"f": f["id"]})}">Select {f["flight"]}</a></td></tr>'
                       for f in flights_for(a, b, date))
        return out("Results", f"<h1>{CITIES[a]} → {CITIES[b]} on {e(date)}</h1><table><tr><th>Flight</th>"
                   f"<th>Departs</th><th>Price</th><th></th></tr>{rows}</table>")
    if path == "/book":
        fid = q.get("f") or form.get("f", "")
        try:
            a, b, date = fid.split("-", 1)[1][:3], fid.split("-", 1)[1][3:6], fid.split("-", 2)[2]
            f = next(x for x in flights_for(a, b, date) if x["id"] == fid)
        except (IndexError, StopIteration):
            return out("Book", '<div class="card err">Unknown flight.</div>')
        err = ""
        if method == "POST":
            name = form.get("passenger", "").strip()
            if len(name.split()) < 2:
                err = "Enter the passenger's full name."
            else:
                ref = f"QA{len(st.setdefault('bookings', [])) + 1:03d}X"
                st["bookings"].append({**f, "passenger": name, "ref": ref})
                return redirect(f"/confirmation/{ref}")
        return out("Book", (f'<div class="card err">{e(err)}</div>' if err else "") +
                   f'<h1>Book {f["flight"]}</h1><p>{CITIES[a]} → {CITIES[b]}, {e(date)} at {f["depart"]}, '
                   f'${f["price"]}</p><form method=post action="/book"><input type=hidden name=f value="{e(fid)}">'
                   '<label for=passenger>Passenger full name</label><input id=passenger name=passenger><br>'
                   '<button>Confirm booking</button></form>')
    if path.startswith("/confirmation/"):
        bk = next((x for x in st.get("bookings", []) if x["ref"] == path[14:]), None)
        if bk:
            return out("Booked", f'<div class="card ok"><h1>Booking confirmed: {bk["ref"]}</h1><p>{e(bk["passenger"])}'
                       f', {bk["flight"]} {CITIES[bk["from"]]} → {CITIES[bk["to"]]} on {bk["date"]} at '
                       f'{bk["depart"]}.</p></div>')
    if path == "/bookings":
        rows = "".join(f'<li>{b["ref"]}: {e(b["passenger"])}, {b["flight"]} on {b["date"]}</li>'
                       for b in st.get("bookings", []))
        return out("Bookings", f"<h1>My bookings</h1><ul>{rows or '<li>No bookings yet.</li>'}</ul>")
    return Response(page("Quill Air", "Not found", nav, "<h1>Page not found</h1>"), 404)


SITES = {"shop.demo": shop, "help.demo": help_center, "flights.demo": flights}


@dataclass
class DemoWeb:
    """Per-run state for every demo site (cart, orders, tickets, bookings)."""
    state: dict = field(default_factory=lambda: {h: {} for h in SITES})

    def handle(self, host: str, method: str, path: str, query: str, body: str) -> Response:
        one = lambda d: {k: v[0] for k, v in parse_qs(d, keep_blank_values=True).items()}
        return SITES[host](self.state[host], method, path or "/", one(query), one(body or ""))
