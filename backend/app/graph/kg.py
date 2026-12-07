"""Build a knowledge graph from the documents in the vector store and retrieve multi-hop evidence from it.

Extraction: a rule-based extractor (capitalised phrases, acronyms, `code`, **bold** terms; the words between
two entities in a sentence become the relation) or an LLM that writes (subject | relation | object) triples.
Retrieval: link question entities to nodes, expand a k-hop neighbourhood, rank triples with personalised
PageRank and rank reasoning paths by embedding similarity to the question.
"""
from __future__ import annotations

import itertools
import json
import re
import threading
import time
from collections import Counter

import networkx as nx
import numpy as np

from app.core.auth import user_data_dir, user_scope
from app.providers.embeddings import embed_texts
from app.providers.llm import chat
from app.rag.vectorstore import get_vector_store

STOP = {
    "a", "an", "the", "this", "that", "these", "those", "it", "its", "in", "on", "at", "for", "of", "to", "and", "or",
    "but", "if", "when", "while", "with", "each", "every", "both", "all", "some", "most", "many", "more", "less", "use",
    "using", "by", "from", "as", "is", "are", "be", "can", "you", "your", "we", "our", "they", "their", "there", "here",
    "what", "which", "who", "how", "why", "where", "one", "two", "three", "first", "then", "also", "only", "such", "so",
    "current", "common", "type", "examples", "pros", "cons", "example", "note", "step", "after", "before", "about",
}
ENTITY_RE = re.compile(
    r"`([^`]{2,40})`"                                         # code spans
    r"|\*\*([^*]{2,50})\*\*"                                  # bold terms
    r"|\b((?:[A-Z][\w.+\-]*|\d+[A-Za-z][\w\-]*)(?:\s+(?:of\s+|for\s+|de\s+)?[A-Z][\w.+\-]*)*)"  # capitalised phrases
    r"|\b((?:19|20)\d{2})\b"                                  # years
)
ACRONYM_DEF = re.compile(r"([A-Z][\w\-]+(?:[ \t]+[A-Z][\w\-]+)+)[ \t]+\(([A-Z][A-Za-z0-9\-]{1,10})\)")
LLM_PROMPT = (
    "Extract knowledge-graph triples from the text. Output one triple per line as: subject | relation | object. "
    "Use short noun phrases for entities and a short verb phrase for the relation. No other text.\n\nText:\n{text}"
)

HOP_THRESHOLD = 0.2
_lock = threading.Lock()
_graphs: dict[str | None, nx.DiGraph] = {}  # keyed by user (None = shared workspace when auth is off)
_embs: dict[str | None, dict[str, np.ndarray]] = {}


def _path():
    return user_data_dir() / "knowledge_graph.json"


def key(name: str) -> str:
    name = re.sub(r"['’]s$", "", name.strip().strip(".,;:!?\"'()[]"))
    return re.sub(r"\s+", " ", name).lower()


def sentences(text: str) -> list[str]:
    text = re.sub(r"^\s*(#+|[-*]|\d+\.|\|)\s*", "", text, flags=re.M).replace("|", ". ")
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if len(s.strip()) > 3]


def _clean_relation(between: str) -> str | None:
    words = re.sub(r"[`*'’]", "", between).strip(" ,;:-").split()
    while words and words[0].lower() in {"the", "a", "an", "s"}:
        words.pop(0)
    while words and words[-1].lower() in {"the", "a", "an"}:
        words.pop()
    if not words or len(words) > 6 or any(w in {",", ";"} for w in words) or "," in between or ";" in between:
        return None
    return " ".join(words).lower()


def _mentions(sent: str, mid_sentence: set[str]) -> list[tuple[int, int, str]]:
    out = []
    for m in ENTITY_RE.finditer(sent):
        raw = next(g for g in m.groups() if g)
        start = m.start() + m.group(0).find(raw)
        words = raw.split()
        while words and words[0].lower() in STOP:
            start += sent[start:].find(words[1]) if len(words) > 1 else 0
            words.pop(0)
        if not words:
            continue
        name = " ".join(words).rstrip(".")
        k = key(name)
        if len(k) < 2 or k in STOP:
            continue
        single_common = len(words) == 1 and name[0].isupper() and name[1:].islower() and not m.group(2) and not m.group(1)
        if single_common and start == 0 and k not in mid_sentence:
            continue
        out.append((start, start + len(name), name))
    return out


def extract_rule_based(chunks: list[dict]) -> list[dict]:
    """Return triples [{subject, relation, object, evidence, source}]."""
    sents = [(s, c["metadata"].get("source", ""), c["metadata"].get("doc_id", "")) for c in chunks for s in sentences(c["text"])]
    mid = {key(m.group(0)) for s, *_ in sents for m in re.finditer(r"(?<!^)(?<![.!?]\s)\b[A-Z][\w\-]+", s)}
    triples = []
    for sent, source, doc_id in sents:
        ms = _mentions(sent, mid)
        for (s1, e1, n1), (s2, e2, n2) in itertools.pairwise(ms):
            if key(n1) == key(n2):
                continue
            rel = _clean_relation(sent[e1:s2])
            triples.append({"subject": n1, "relation": rel or "related to", "object": n2,
                            "evidence": sent, "source": source, "doc_id": doc_id, "weak": rel is None})
        if len(ms) > 2:  # non-adjacent co-occurrence edges, weak
            for (_, _, a), (_, _, b) in itertools.combinations(ms, 2):
                if key(a) != key(b):
                    triples.append({"subject": a, "relation": "related to", "object": b,
                                    "evidence": sent, "source": source, "doc_id": doc_id, "weak": True})
    return triples


def extract_llm(chunks: list[dict], model: str) -> tuple[list[dict], float]:
    triples, cost = [], 0.0
    for c in chunks:
        res = chat([{"role": "user", "content": LLM_PROMPT.format(text=c["text"][:2000])}], model, 0.0, 400, "graph-extract")
        cost += res.cost_usd
        for line in res.text.splitlines():
            parts = [p.strip(" -*\t") for p in line.split("|")]
            if len(parts) == 3 and all(parts) and all(len(p) < 60 for p in parts):
                triples.append({"subject": parts[0], "relation": parts[1].lower(), "object": parts[2],
                                "evidence": f"{parts[0]} {parts[1]} {parts[2]}.", "source": c["metadata"].get("source", ""),
                                "doc_id": c["metadata"].get("doc_id", ""), "weak": False})
    return triples, cost


def _aliases(chunks: list[dict]) -> dict[str, str]:
    """'Retrieval-Augmented Generation (RAG)' -> {'rag': 'retrieval-augmented generation'}."""
    out = {}
    for c in chunks:
        for long, short in ACRONYM_DEF.findall(c["text"]):
            out[key(short)] = key(long)
    return out


def build(extractor: str = "rules", model: str | None = None) -> dict:
    start = time.perf_counter()
    chunks = get_vector_store().all_chunks()
    if not chunks:
        reset()
        raise ValueError("The knowledge base is empty. Load the samples or upload documents first.")
    cost = 0.0
    if extractor == "llm":
        triples, cost = extract_llm(chunks, model)
    else:
        triples = extract_rule_based(chunks)
    alias = _aliases(chunks)
    labels: dict[str, Counter] = {}
    g = nx.DiGraph()
    for t in triples:
        a, b = (alias.get(key(t[x]), key(t[x])) for x in ("subject", "object"))
        if a == b:
            continue
        for k_, surface in ((a, t["subject"]), (b, t["object"])):
            labels.setdefault(k_, Counter())[surface] += 1
            g.add_node(k_)
        if g.has_edge(a, b):
            e = g.edges[a, b]
            if t["weak"] and not e["weak"]:
                continue
            if e["weak"] and not t["weak"]:
                e.update(relation=t["relation"], weak=False, evidence=[], docs=[], rel_docs={}, weight=0.0)
            elif not t["weak"] and t["relation"] not in e["relation"].split("; "):
                e["relation"] += f"; {t['relation']}"
        else:
            g.add_edge(a, b, relation=t["relation"], weak=t["weak"], evidence=[], docs=[], rel_docs={}, weight=0.0)
        e = g.edges[a, b]
        # which documents state each relation, so deleting a document also drops the relations only it stated
        docs_for_rel = e["rel_docs"].setdefault(t["relation"] if t["relation"] in e["relation"].split("; ") else e["relation"], [])
        if t["doc_id"] not in docs_for_rel:
            docs_for_rel.append(t["doc_id"])
        e["weight"] += 0.3 if t["weak"] else 1.0
        new_doc = all(ev["doc_id"] != t["doc_id"] for ev in e["evidence"])
        if new_doc or (len(e["evidence"]) < 3 and not any(ev["text"] == t["evidence"] for ev in e["evidence"])):
            e["evidence"].append({"text": t["evidence"], "source": t["source"], "doc_id": t["doc_id"]})
        if t["doc_id"] not in e["docs"]:
            e["docs"].append(t["doc_id"])
    for n in g.nodes:
        g.nodes[n]["label"] = labels[n].most_common(1)[0][0]
        g.nodes[n]["sources"] = sorted({ev["source"] for _, _, d in g.edges(n, data=True) for ev in d["evidence"]}
                                       | {ev["source"] for _, _, d in g.in_edges(n, data=True) for ev in d["evidence"]})
    und = g.to_undirected()
    communities = nx.community.louvain_communities(und, weight="weight", seed=42) if g.number_of_edges() else []
    for i, comm in enumerate(sorted(communities, key=len, reverse=True)):
        for n in comm:
            g.nodes[n]["community"] = i
    top = sorted(g.nodes, key=lambda n: -g.degree(n, weight="weight"))[:150]
    pos = nx.spring_layout(und.subgraph(top), seed=42, k=1.2 / max(len(top), 1) ** 0.5, weight="weight") if top else {}
    for n, (x, y) in pos.items():
        g.nodes[n]["x"], g.nodes[n]["y"] = round(float(x), 4), round(float(y), 4)
    g.graph.update(extractor=extractor, doc_ids=sorted({c["metadata"].get("doc_id", "") for c in chunks}))
    names = list(g.nodes)
    emb = embed_texts([g.nodes[n]["label"] for n in names]) if names else []
    with _lock:
        _graphs[user_scope()], _embs[user_scope()] = g, dict(zip(names, emb))
        _save(g)
    # a document deleted while this build was reading the chunks must not come back through it
    for doc_id in set(g.graph["doc_ids"]) - {d["doc_id"] for d in get_vector_store().documents()}:
        remove_doc(doc_id)
    return {**stats(), "extractor": extractor, "chunks": len(chunks), "triples": len(triples),
            "build_ms": round((time.perf_counter() - start) * 1000, 1), "cost_usd": round(cost, 6)}


def _save(g: nx.DiGraph) -> None:
    _path().write_text(json.dumps(nx.node_link_data(g, edges="links")))


def remove_doc(doc_id: str) -> None:
    """Drop facts supported only by a deleted document; facts also found in other documents stay."""
    g = get_graph()
    if g is None:
        return
    with _lock:
        for a, b, d in list(g.edges(data=True)):
            d["docs"] = [x for x in d.get("docs", []) if x != doc_id]
            d["evidence"] = [ev for ev in d["evidence"] if ev.get("doc_id") != doc_id]
            if not d["docs"]:
                g.remove_edge(a, b)
                continue
            if "rel_docs" in d:
                d["rel_docs"] = {r: ds for r, ds in ((r, [x for x in ds if x != doc_id]) for r, ds in d["rel_docs"].items()) if ds}
                if kept := [r for r in d["relation"].split("; ") if r in d["rel_docs"]]:
                    d["relation"] = "; ".join(kept)
        g.remove_nodes_from([n for n in list(g.nodes) if g.degree(n) == 0])
        for n in g.nodes:
            g.nodes[n]["sources"] = sorted({ev["source"] for *_, d in [*g.out_edges(n, data=True), *g.in_edges(n, data=True)]
                                            for ev in d["evidence"]})
        g.graph["doc_ids"] = [x for x in g.graph.get("doc_ids", []) if x != doc_id]
        emb = _embs.setdefault(user_scope(), {})
        for n in [n for n in emb if n not in g]:
            del emb[n]
        _save(g)


def is_stale() -> bool:
    """True when the knowledge base has documents the graph was not built from."""
    g = get_graph()
    return g is None or not {d["doc_id"] for d in get_vector_store().documents()} <= set(g.graph.get("doc_ids", []))


def reset() -> None:
    """Drop the graph (e.g. after a document is deleted) so stale facts are never served."""
    with _lock:
        _graphs.pop(user_scope(), None)
        _embs.pop(user_scope(), None)
        _path().unlink(missing_ok=True)


def get_graph() -> nx.DiGraph | None:
    uid = user_scope()
    with _lock:
        if uid not in _graphs and (path := _path()).exists():
            g = nx.node_link_graph(json.loads(path.read_text()), directed=True, edges="links")
            names = list(g.nodes)
            _graphs[uid] = g
            _embs[uid] = dict(zip(names, embed_texts([g.nodes[n]["label"] for n in names]))) if names else {}
        return _graphs.get(uid)


def stats() -> dict:
    g = get_graph()
    if g is None:
        return {"built": False, "nodes": 0, "edges": 0, "communities": 0}
    return {"built": True, "nodes": g.number_of_nodes(), "edges": g.number_of_edges(),
            "strong_edges": sum(1 for *_, d in g.edges(data=True) if not d["weak"]),
            "communities": len({d.get("community") for _, d in g.nodes(data=True) if "community" in d})}


def link_entities(question: str, g: nx.DiGraph, top: int = 3) -> list[dict]:
    """Exact (word-boundary) mentions first, longest first; fall back to embedding similarity."""
    q = question.lower()
    found, taken = [], []
    for n in sorted(g.nodes, key=len, reverse=True):
        if len(n) < 2:
            continue
        for m in re.finditer(rf"(?<![\w-]){re.escape(n)}(?![\w-])", q):
            if not any(m.start() < e and s < m.end() for s, e in taken):
                taken.append((m.start(), m.end()))
                found.append({"id": n, "label": g.nodes[n]["label"], "match": "exact", "score": 1.0})
                break
    if found:
        return found[:top]
    emb = _embs.get(user_scope(), {})
    names = list(emb)
    if not names:
        return []
    qv = embed_texts([question])[0]
    sims = np.array([emb[n] for n in names]) @ qv
    return [{"id": names[i], "label": g.nodes[names[i]]["label"], "match": "semantic", "score": round(float(sims[i]), 3)}
            for i in np.argsort(-sims)[:2] if sims[i] > 0.35]


def _triple(g: nx.DiGraph, a: str, b: str) -> dict:
    d = g.edges[a, b]
    return {"source": a, "target": b, "subject": g.nodes[a]["label"], "relation": d["relation"],
            "object": g.nodes[b]["label"], "weak": d["weak"], "evidence": d["evidence"]}


def _path_triples(g: nx.DiGraph, path: list[str]) -> list[dict]:
    return [_triple(g, a, b) if g.has_edge(a, b) else _triple(g, b, a) for a, b in itertools.pairwise(path)]


def path_label(g: nx.DiGraph, path: list[str]) -> str:
    out = g.nodes[path[0]]["label"]
    for a, b in itertools.pairwise(path):
        rel = g.edges[a, b]["relation"] if g.has_edge(a, b) else g.edges[b, a]["relation"]
        out += f" —{rel}→ " if g.has_edge(a, b) else f" ←{rel}— "
        out += g.nodes[b]["label"]
    return out


def _path_text(triples: list[dict]) -> str:
    return " ; ".join(f"{t['subject']} {t['relation']} {t['object']}" for t in triples)


def query(question: str, hops: int = 4, max_triples: int = 20, strong_only: bool = True) -> dict:
    g = get_graph()
    if g is None or not g.number_of_nodes():
        raise ValueError("Build the knowledge graph first.")
    t0 = time.perf_counter()
    seeds = link_entities(question, g)
    view = g.edge_subgraph([(a, b) for a, b, d in g.edges(data=True) if not (strong_only and d["weak"])]).to_undirected()
    seed_ids = [s["id"] for s in seeds if s["id"] in view]
    if not seed_ids:
        return {"seeds": seeds, "paths": [], "triples": [], "context": "", "nodes": [], "ms": 0.0}
    hood: set[str] = set()
    for s in seed_ids:
        hood |= set(nx.single_source_shortest_path_length(view, s, cutoff=hops))
    sub = view.subgraph(hood)
    ppr = nx.pagerank(sub, personalization={s: 1.0 for s in seed_ids}, weight="weight")

    # Supernode pruning: paths may end at a hub ("Nimbus Labs") but not pass through it, or every entity is 2 hops apart.
    degrees = sorted(d for _, d in view.degree())
    hub_cap = max(3, 3 * degrees[len(degrees) // 2])
    hubs = {n for n in sub if view.degree(n) > hub_cap and n not in seed_ids}
    candidates: list[list[str]] = []
    for s in seed_ids:
        for target, p in nx.single_source_shortest_path(sub, s, cutoff=hops).items():
            if (len(p) > 2 or (len(p) == 2 and len(seed_ids) == 1)) and not hubs & set(p[1:-1]):
                candidates.append(p)
    for a, b in itertools.combinations(seed_ids, 2):
        if nx.has_path(sub, a, b) and len(p := nx.shortest_path(sub, a, b)) - 1 <= hops:
            candidates.append(p)
    paths = []
    if candidates:
        # Score each hop by similarity to the question; a path earns credit only for hops above HOP_THRESHOLD,
        # so relevant longer chains beat short ones and irrelevant detours cost score.
        hop_sets = [_path_triples(g, p) for p in candidates]
        hop_texts = sorted({_path_text([t]) for hs in hop_sets for t in hs})
        vecs = embed_texts([question] + hop_texts)
        sim = dict(zip(hop_texts, (vecs[1:] @ vecs[0]).tolist()))
        scores = [sum(sim[_path_text([t])] - HOP_THRESHOLD for t in hs) for hs in hop_sets]
        for i in np.argsort(scores)[::-1][:5]:
            paths.append({"nodes": candidates[i], "text": path_label(g, candidates[i]),
                          "triples": hop_sets[i], "score": round(float(scores[i]), 3)})

    chosen: dict[tuple[str, str], dict] = {}
    for p in paths[:3]:
        for t in p["triples"]:
            chosen[(t["source"], t["target"])] = t
    ranked = sorted(sub.edges, key=lambda e: -(ppr.get(e[0], 0) + ppr.get(e[1], 0)))
    for a, b in ranked:
        if len(chosen) >= max_triples:
            break
        a, b = (a, b) if g.has_edge(a, b) else (b, a)
        chosen.setdefault((a, b), _triple(g, a, b))
    triples = list(chosen.values())
    lines = [f"Path {i + 1}: {p['text']}" for i, p in enumerate(paths[:3])]
    lines += [f"[{i + 1}] {t['subject']} {t['relation']} {t['object']}. (evidence: \"{t['evidence'][0]['text']}\" — {t['evidence'][0]['source']})"
              for i, t in enumerate(triples)]
    return {"seeds": seeds, "paths": paths, "triples": triples, "context": "\n".join(lines),
            "nodes": sorted({n for t in triples for n in (t["source"], t["target"])}),
            "ms": round((time.perf_counter() - t0) * 1000, 1)}


def global_context(max_communities: int = 8, per_community: int = 6) -> str:
    """GraphRAG 'global search' context: one summary block per community (top entities and relations)."""
    g = get_graph()
    if g is None:
        raise ValueError("Build the knowledge graph first.")
    groups: dict[int, list[str]] = {}
    for n, d in g.nodes(data=True):
        if "community" in d:
            groups.setdefault(d["community"], []).append(n)
    blocks = []
    for cid in sorted(groups)[:max_communities]:
        members = sorted(groups[cid], key=lambda n: -g.degree(n, weight="weight"))
        edges = sorted((e for e in g.subgraph(members).edges(data=True) if not e[2]["weak"]),
                       key=lambda e: -e[2]["weight"])[:per_community]
        facts = "; ".join(f"{g.nodes[a]['label']} {d['relation']} {g.nodes[b]['label']}" for a, b, d in edges)
        blocks.append(f"Community {cid + 1} ({', '.join(g.nodes[n]['label'] for n in members[:8])}): {facts or 'co-mentioned topics'}")
    return "\n".join(blocks)


def communities() -> list[dict]:
    g = get_graph()
    if g is None:
        return []
    groups: dict[int, list[str]] = {}
    for n, d in g.nodes(data=True):
        if "community" in d:
            groups.setdefault(d["community"], []).append(n)
    return [{"id": cid, "size": len(m),
             "top": [g.nodes[n]["label"] for n in sorted(m, key=lambda n: -g.degree(n, weight="weight"))[:8]]}
            for cid, m in sorted(groups.items())]


def view(limit: int = 120, focus: list[str] | None = None) -> dict:
    g = get_graph()
    if g is None:
        return {"nodes": [], "edges": [], "stats": stats()}
    keep = [n for n in sorted(g.nodes, key=lambda n: -g.degree(n, weight="weight")) if "x" in g.nodes[n]][:limit]
    keep_set = set(keep) | {n for n in (focus or []) if n in g and "x" in g.nodes[n]}
    nodes = [{"id": n, "label": g.nodes[n]["label"], "degree": g.degree(n), "community": g.nodes[n].get("community", -1),
              "x": g.nodes[n]["x"], "y": g.nodes[n]["y"]} for n in keep_set]
    edges = [{"source": a, "target": b, "relation": d["relation"], "weak": d["weak"]}
             for a, b, d in g.edges(data=True) if a in keep_set and b in keep_set]
    return {"nodes": nodes, "edges": edges, "stats": stats()}


def entity(name: str) -> dict:
    g = get_graph()
    k = key(name)
    if g is None or k not in g:
        raise KeyError(name)
    rels = [_triple(g, k, b) for b in g.successors(k)] + [_triple(g, a, k) for a in g.predecessors(k)]
    return {"id": k, "label": g.nodes[k]["label"], "community": g.nodes[k].get("community"),
            "sources": g.nodes[k]["sources"], "relations": sorted(rels, key=lambda t: t["weak"])}
