"""Sample JSON schemas, inputs and tools for the structured-output playground and its benchmark."""
import datetime as dt
import json
from pathlib import Path

EVAL_FILE = Path(__file__).resolve().parents[2] / "sample_data" / "structured_eval.json"

SCHEMAS: dict[str, dict] = {
    "support_ticket": {
        "title": "Support ticket triage",
        "schema": {
            "type": "object",
            "properties": {
                "category": {"type": "string", "enum": ["billing", "technical", "account", "feedback"]},
                "priority": {"type": "string", "enum": ["low", "medium", "high", "urgent"]},
                "sentiment": {"type": "string", "enum": ["positive", "neutral", "negative"]},
                "summary": {"type": "string", "maxLength": 120},
                "needs_human": {"type": "boolean"},
            },
            "required": ["category", "priority", "sentiment", "summary", "needs_human"],
            "additionalProperties": False,
        },
        "input": "Hi, I was charged twice for my March subscription and the second charge pushed my account into "
                 "overdraft. I need this refunded today please, this is really frustrating.",
    },
    "invoice": {
        "title": "Invoice extraction",
        "schema": {
            "type": "object",
            "properties": {
                "invoice_number": {"type": "string"},
                "vendor": {"type": "string"},
                "date": {"type": "string", "format": "date"},
                "currency": {"type": "string", "enum": ["USD", "EUR", "GBP"]},
                "total": {"type": "number", "minimum": 0},
                "line_items": {
                    "type": "array",
                    "maxItems": 6,
                    "items": {
                        "type": "object",
                        "properties": {
                            "description": {"type": "string"},
                            "quantity": {"type": "integer", "minimum": 1},
                            "unit_price": {"type": "number", "minimum": 0},
                        },
                        "required": ["description", "quantity", "unit_price"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["invoice_number", "vendor", "date", "currency", "total", "line_items"],
            "additionalProperties": False,
        },
        "input": "INVOICE INV-2041 from Northwind Analytics Inc., issued 2026-10-15. Bill to: Contoso Retail. "
                 "3 x Dashboard licence at $120.00 each; 1 x Onboarding workshop at $450.00. Total due: USD 810.00.",
    },
    "meeting": {
        "title": "Meeting from an email",
        "schema": {
            "type": "object",
            "properties": {
                "title": {"type": "string", "maxLength": 80},
                "date": {"type": "string", "format": "date"},
                "start_time": {"type": "string", "pattern": "^\\d{2}:\\d{2}$"},
                "duration_minutes": {"type": "integer", "minimum": 5, "maximum": 480},
                "attendees": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
                "location": {"type": ["string", "null"]},
            },
            "required": ["title", "date", "start_time", "duration_minutes", "attendees", "location"],
            "additionalProperties": False,
        },
        "input": "Hi Priya and Marco, let's do the Q4 roadmap review on 2026-11-03 at 14:30. It should take about "
                 "90 minutes. We'll meet in the Harbor conference room. Thanks, Dana",
    },
    "review": {
        "title": "Product review",
        "schema": {
            "type": "object",
            "properties": {
                "product": {"type": "string"},
                "rating": {"type": "integer", "minimum": 1, "maximum": 5},
                "pros": {"type": "array", "items": {"type": "string"}, "maxItems": 4},
                "cons": {"type": "array", "items": {"type": "string"}, "maxItems": 4},
                "would_recommend": {"type": "boolean"},
            },
            "required": ["product", "rating", "pros", "cons", "would_recommend"],
            "additionalProperties": False,
        },
        "input": "The AeroPress Go is my new travel favourite: compact, easy to clean and it makes a great cup. "
                 "The plastic feels a bit cheap though. Four stars, I'd recommend it to anyone who travels.",
    },
}

# ---- Function-calling tools: deterministic demo data, so results are reproducible ----

WEATHER = {"tokyo": (18, "cloudy"), "paris": (14, "light rain"), "cairo": (29, "sunny"), "new york": (12, "windy"),
           "london": (11, "overcast"), "sydney": (22, "sunny"), "mumbai": (31, "humid"), "toronto": (6, "snow")}
USD_RATES = {"USD": 1.0, "EUR": 0.92, "GBP": 0.79, "JPY": 151.2, "INR": 83.4, "CAD": 1.37}

TOOLS: list[dict] = [
    {"name": "get_weather", "description": "Current weather for a city (demo data).",
     "parameters": {"type": "object", "properties": {
         "city": {"type": "string", "maxLength": 60}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
         "required": ["city", "unit"], "additionalProperties": False}},
    {"name": "convert_currency", "description": "Convert an amount between currencies (fixed demo rates).",
     "parameters": {"type": "object", "properties": {
         "amount": {"type": "number", "minimum": 0},
         "from_currency": {"type": "string", "enum": list(USD_RATES)},
         "to_currency": {"type": "string", "enum": list(USD_RATES)}},
         "required": ["amount", "from_currency", "to_currency"], "additionalProperties": False}},
    {"name": "calculator", "description": "Evaluate an arithmetic expression such as 0.175 * 2340.",
     "parameters": {"type": "object", "properties": {"expression": {"type": "string", "maxLength": 100}},
                    "required": ["expression"], "additionalProperties": False}},
    {"name": "days_between", "description": "Number of days from one date to another.",
     "parameters": {"type": "object", "properties": {
         "start": {"type": "string", "format": "date"}, "end": {"type": "string", "format": "date"}},
         "required": ["start", "end"], "additionalProperties": False}},
    {"name": "create_support_ticket", "description": "Open a support ticket (dry run: nothing is saved).",
     "parameters": {"type": "object", "properties": {
         "title": {"type": "string", "maxLength": 80},
         "category": {"type": "string", "enum": ["billing", "technical", "account", "feedback"]},
         "priority": {"type": "string", "enum": ["low", "medium", "high", "urgent"]}},
         "required": ["title", "category", "priority"], "additionalProperties": False}},
    {"name": "search_knowledge_base", "description": "Search the user's knowledge base documents.",
     "parameters": {"type": "object", "properties": {
         "query": {"type": "string", "maxLength": 200}, "k": {"type": "integer", "minimum": 1, "maximum": 5}},
         "required": ["query", "k"], "additionalProperties": False}},
]
TOOL_BY_NAME = {t["name"]: t for t in TOOLS}


def run_tool(name: str, args: dict) -> dict:
    """Execute a validated tool call. Raises ValueError for inputs the demo can't answer."""
    if name == "get_weather":
        city = args["city"].strip().lower()
        if city not in WEATHER:
            raise ValueError(f"No weather data for '{args['city']}'; known cities: {', '.join(c.title() for c in WEATHER)}")
        c, cond = WEATHER[city]
        temp = round(c * 9 / 5 + 32, 1) if args["unit"] == "fahrenheit" else c
        return {"city": args["city"].strip().title(), "temperature": temp, "unit": args["unit"], "conditions": cond}
    if name == "convert_currency":
        usd = args["amount"] / USD_RATES[args["from_currency"]]
        return {"amount": args["amount"], "from": args["from_currency"], "to": args["to_currency"],
                "result": round(usd * USD_RATES[args["to_currency"]], 2)}
    if name == "calculator":
        from app.agent.router import _safe_eval

        expr = args["expression"].replace("^", "**").replace("×", "*").replace(",", "")
        return {"expression": args["expression"], "result": round(_safe_eval(expr), 6)}
    if name == "days_between":
        a, b = dt.date.fromisoformat(args["start"]), dt.date.fromisoformat(args["end"])
        return {"start": args["start"], "end": args["end"], "days": (b - a).days}
    if name == "create_support_ticket":
        return {"ticket_id": "TCK-DRYRUN", "status": "not saved (demo)", **args}
    if name == "search_knowledge_base":
        from app.rag.pipeline import retrieve

        hits = retrieve(args["query"], args["k"])
        return {"results": [{"source": h["metadata"]["source"], "text": h["text"][:400]} for h in hits]}
    raise ValueError(f"Unknown tool '{name}'")


def eval_cases() -> dict:
    return json.loads(EVAL_FILE.read_text())
