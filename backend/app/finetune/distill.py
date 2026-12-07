"""Distillation with synthetic data: a teacher LLM writes labelled support tickets, filters drop bad or leaked rows,
and a small student model is LoRA-trained on what is left, then tested on real tickets it never saw."""
import contextvars
import json
import random
import re
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

from app.core.auth import user_data_dir, user_scope
from app.finetune import lora
from app.providers import llm

TEMPLATE_TEACHER = "builtin:template"
TOPICS = {
    "billing": ["being charged twice this month", "a refund for an unused month", "a wrong amount on the invoice",
                "a price increase on their plan", "a failed payment that still took money", "needing a receipt for taxes",
                "switching from monthly to annual billing", "a charge they don't recognise", "updating the credit card",
                "a promo code that wasn't applied"],
    "technical": ["the mobile app crashing on startup", "the dashboard loading very slowly", "the export to CSV failing",
                  "sync between phone and laptop not working", "an error 500 when saving", "notifications not arriving",
                  "the API returning timeouts", "file uploads getting stuck at 99%", "dark mode breaking the layout",
                  "the integration with Slack disconnecting"],
    "account": ["not receiving the password reset email", "changing the email address on the account",
                "turning on two-factor authentication", "being locked out after too many attempts",
                "deleting their account and data", "adding a teammate to the workspace", "merging two accounts",
                "changing the account owner", "a username that is already taken", "logging in with Google stopped working"],
    "feedback": ["loving the new dark mode", "wishing there was a calendar view", "praising a helpful support agent",
                 "finding the new menu confusing", "requesting keyboard shortcuts", "liking the faster search",
                 "suggesting an offline mode", "the onboarding tutorial being too long", "wanting more chart types",
                 "thanking the team for a recent fix"],
}
PERSONAS = ["a frustrated small-business owner", "a polite student", "an IT admin at a large company",
            "a long-time customer", "a non-native English speaker", "someone typing quickly on their phone",
            "a new user on a free trial", "a manager writing on behalf of their team"]
SYSTEM = ("You write realistic messages that CUSTOMERS send to a software company's support inbox. Write as the customer, "
          "in first person, one or two sentences, no greeting and no signature. Reply with the message text only.")
FEW_SHOT = [{"role": "user", "content": "Customer: a busy parent. Topic: a refund for an unused month."},
            {"role": "assistant", "content": "I forgot to cancel before renewal and haven't used the app at all this month, "
                                             "can I get that charge refunded?"}]
MAX_WORDS, MIN_WORDS = 60, 4
SIMILAR = 0.7  # word-set Jaccard above which two tickets count as the same ticket


def real_tickets() -> list[dict]:
    """The 48 human-written tickets. They are only ever used as the test set."""
    data = json.loads((lora.SAMPLES / "support_tickets.json").read_text())
    return [{"text": t, "label": label} for t, label in zip(data["texts"], data["labels"])]


def as_examples(rows: list[dict]) -> list[dict]:
    return [{"prompt": f"{lora.TICKET_INSTRUCTION}\nTicket: {r['text']}", "completion": json.dumps({"category": r["label"]})}
            for r in rows]


def plan(per_category: int) -> list[tuple[str, str, str]]:
    """(category, topic, persona) prompts that rotate topics and personas, so the data isn't 40 copies of one ticket."""
    out = []
    for i in range(per_category):
        for c, (cat, topics) in enumerate(TOPICS.items()):
            out.append((cat, topics[i % len(topics)], PERSONAS[(i * 3 + c) % len(PERSONAS)]))
    return out


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9']+", text.lower()))


def similar(a: str, b: str) -> bool:
    wa, wb = _words(a), _words(b)
    return bool(wa and wb) and len(wa & wb) / len(wa | wb) >= SIMILAR


def clean(text: str) -> str:
    text = re.sub(r"^\s*(customer|message|ticket)\s*:\s*", "", text.strip(), flags=re.IGNORECASE)
    text = next((line for line in text.splitlines() if line.strip()), "")
    return re.sub(r"\s+", " ", text).strip().strip('"“”').strip()


def parse_label(text: str) -> str | None:
    """First category name the reply mentions (small models wrap it in JSON, markdown or prose)."""
    hits = [(m.start(), cat) for cat in TOPICS for m in [re.search(rf"\b{cat}\b", text.lower())] if m]
    return min(hits)[1] if hits else None


def template_ticket(rng: random.Random, topic: str) -> str:
    """No-LLM stand-in for a teacher: fills sentence templates, so the pipeline also runs offline."""
    body = rng.choice(["I need help with {t}.", "Can you look into {t}?", "I'm writing about {t}.",
                       "What's going on with {t}?", "I have a problem: {t}.", "Please help, it's about {t}."])
    tail = rng.choice(["", " Thanks.", " This is urgent.", " I've asked before.", " Any update would be great."])
    return rng.choice(["", "Hi, ", "Hello team, ", "Quick question: "]) + body.format(t=topic) + tail


def _teacher_write(teacher: str, rng: random.Random, cat: str, topic: str, persona: str) -> tuple[str, float]:
    if teacher == TEMPLATE_TEACHER:
        return template_ticket(rng, topic), 0.0
    r = llm.chat([{"role": "system", "content": SYSTEM}, *FEW_SHOT, {"role": "user", "content": f"Customer: {persona}. Topic: {topic}."}],
                 teacher, temperature=0.9, max_tokens=80, feature="distill")
    return r.text, r.cost_usd


def teacher_label(teacher: str, text: str) -> tuple[str | None, float]:
    r = llm.chat([{"role": "user", "content": f"{lora.TICKET_INSTRUCTION}\nTicket: {text}"}], teacher,
                 temperature=0.0, max_tokens=24, feature="distill")
    return parse_label(r.text), r.cost_usd


def datasets_dir() -> Path:
    d = user_data_dir() / "distill"
    d.mkdir(parents=True, exist_ok=True)
    return d


@dataclass
class GenJob:
    name: str
    teacher: str
    params: dict
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    status: str = "queued"
    phase: str = "Queued"
    done: int = 0
    total: int = 0
    rows: list = field(default_factory=list)
    dropped: dict = field(default_factory=dict)
    dropped_samples: list = field(default_factory=list)
    teacher_eval: dict | None = None
    teacher_eval_error: str | None = None
    cost_usd: float = 0.0
    error: str | None = None
    started: float = field(default_factory=time.time)
    finished: float | None = None
    cancel: bool = False
    owner: str | None = None

    def public(self) -> dict:
        d = asdict(self)
        d.pop("cancel")
        d.pop("owner")
        d["elapsed_s"] = round((self.finished or time.time()) - self.started, 1)
        return d


GEN_JOBS: dict[str, GenJob] = {}
_gen_lock = threading.Lock()


def _drop(job: GenJob, reason: str, text: str, label: str) -> None:
    job.dropped[reason] = job.dropped.get(reason, 0) + 1
    if len(job.dropped_samples) < 12:
        job.dropped_samples.append({"text": text, "label": label, "reason": reason})


def evaluate_teacher(job: GenJob) -> dict:
    samples, t0 = [], time.perf_counter()
    for t in real_tickets():
        if job.cancel:
            raise lora.Cancelled
        pred, cost = teacher_label(job.teacher, t["text"])
        job.cost_usd += cost
        samples.append({**t, "predicted": pred, "correct": pred == t["label"]})
        job.done += 1
    return {"accuracy": round(sum(s["correct"] for s in samples) / len(samples), 4),
            "ms_per_ticket": round((time.perf_counter() - t0) * 1000 / len(samples)), "samples": samples}


def _run(job: GenJob) -> None:
    p = job.params
    try:
        job.status = "running"
        rng, real = random.Random(0), [t["text"] for t in real_tickets()]
        prompts = plan(p["per_category"])
        llm_teacher = job.teacher != TEMPLATE_TEACHER
        job.total = len(prompts) + (len(real) if llm_teacher and p["evaluate_teacher"] else 0)
        job.phase = "Teacher writing tickets"
        for cat, topic, persona in prompts:
            if job.cancel:
                raise lora.Cancelled
            raw, cost = _teacher_write(job.teacher, rng, cat, topic, persona)
            job.cost_usd += cost
            text = clean(raw)
            n = len(text.split())
            if not MIN_WORDS <= n <= MAX_WORDS:
                _drop(job, "too short or too long", text, cat)
            elif any(similar(text, r) for r in real):
                _drop(job, "copies a test ticket", text, cat)
            elif any(similar(text, r["text"]) for r in job.rows):
                _drop(job, "near-duplicate", text, cat)
            elif llm_teacher and p["label_check"] and (got := teacher_label(job.teacher, text))[0] != cat:
                job.cost_usd += got[1]
                _drop(job, "teacher's label disagrees", text, cat)
            else:
                if llm_teacher and p["label_check"]:
                    job.cost_usd += got[1]
                job.rows.append({"text": text, "label": cat, "topic": topic, "persona": persona})
            job.done += 1
        if not job.rows:
            raise ValueError("Every generated ticket was filtered out; try another teacher or more tickets")
        _save(job)  # the tickets are usable even if the optional teacher scoring below fails
        if llm_teacher and p["evaluate_teacher"]:
            job.phase = "Teacher classifying the real test tickets"
            try:
                job.teacher_eval = evaluate_teacher(job)
            except lora.Cancelled:
                raise
            except Exception as e:  # noqa: BLE001
                job.teacher_eval_error = f"Teacher scoring failed; the dataset was saved without it: {e}"
            _save(job)
        job.status, job.phase = "completed", "Done"
    except lora.Cancelled:
        job.status, job.phase = "cancelled", "Cancelled"
    except Exception as e:  # noqa: BLE001
        job.status, job.phase, job.error = "failed", "Failed", str(e)
    finally:
        job.finished = time.time()
        _gen_lock.release()


def _save(job: GenJob) -> None:
    job.cost_usd = round(job.cost_usd, 6)
    (datasets_dir() / f"{job.name}.json").write_text(json.dumps(
        {"name": job.name, "teacher": job.teacher, "created": time.time(), "rows": job.rows, "dropped": job.dropped,
         "teacher_eval": job.teacher_eval and {k: v for k, v in job.teacher_eval.items() if k != "samples"},
         "cost_usd": job.cost_usd}, indent=1))


def start_generation(name: str, teacher: str, params: dict) -> GenJob:
    if not _gen_lock.acquire(blocking=False):
        raise RuntimeError("A dataset is already being generated; wait for it or cancel it")
    job = GenJob(name=name, teacher=teacher, params=params, owner=user_scope())
    GEN_JOBS[job.id] = job
    threading.Thread(target=contextvars.copy_context().run, args=(_run, job), daemon=True).start()
    return job


def user_gen_jobs() -> list[GenJob]:
    return [j for j in GEN_JOBS.values() if j.owner == user_scope()]


def list_datasets() -> list[dict]:
    out = []
    for f in sorted(datasets_dir().glob("*.json")):
        d = json.loads(f.read_text())
        out.append({k: d[k] for k in ("name", "teacher", "created", "dropped", "teacher_eval", "cost_usd")} | {"rows": len(d["rows"])})
    return out


def load_dataset(name: str) -> dict:
    return json.loads((datasets_dir() / f"{name}.json").read_text())
