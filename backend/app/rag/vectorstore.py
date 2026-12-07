"""Vector database layer: ChromaDB (local, default) or Supabase pgvector."""
import uuid
from typing import Any

from app.config import get_settings
from app.providers.embeddings import embed_texts, get_embedder


class ChromaStore:
    name = "chroma"

    def __init__(self):
        import chromadb

        s = get_settings()
        self.client = chromadb.PersistentClient(path=str(s.data_dir / "chroma"))
        safe = get_embedder().name.replace("/", "_")[-40:]
        self.col = self.client.get_or_create_collection(f"kb_{safe}", metadata={"hnsw:space": "cosine"})

    def add(self, texts: list[str], metadatas: list[dict]) -> list[str]:
        ids = [str(uuid.uuid4()) for _ in texts]
        vecs = embed_texts(texts).tolist()
        self.col.add(ids=ids, documents=texts, metadatas=metadatas, embeddings=vecs)
        return ids

    def search(self, query: str, k: int, where: dict | None = None) -> list[dict[str, Any]]:
        if self.col.count() == 0:
            return []
        qv = embed_texts([query]).tolist()
        res = self.col.query(query_embeddings=qv, n_results=min(k, self.col.count()), where=where or None)
        return [
            {"id": i, "text": d, "metadata": m, "score": round(1 - dist, 4)}
            for i, d, m, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0])
        ]

    def documents(self) -> list[dict]:
        got = self.col.get(include=["metadatas"])
        docs: dict[str, dict] = {}
        for m in got["metadatas"]:
            d = docs.setdefault(m["doc_id"], {"doc_id": m["doc_id"], "source": m["source"],
                                              "category": m.get("category", ""), "chunks": 0})
            d["chunks"] += 1
        return list(docs.values())

    def all_chunks(self) -> list[dict]:
        got = self.col.get(include=["metadatas", "documents", "embeddings"])
        return [{"id": i, "text": d, "metadata": m, "embedding": e}
                for i, d, m, e in zip(got["ids"], got["documents"], got["metadatas"], got["embeddings"])]

    def delete_doc(self, doc_id: str) -> None:
        self.col.delete(where={"doc_id": doc_id})

    def count(self) -> int:
        return self.col.count()


class SupabaseStore:
    """Requires the SQL in supabase/schema.sql (pgvector table + match_documents function)."""
    name = "supabase"

    def __init__(self):
        from supabase import create_client

        s = get_settings()
        self.client = create_client(s.supabase_url, s.supabase_key)

    def add(self, texts: list[str], metadatas: list[dict]) -> list[str]:
        vecs = embed_texts(texts).tolist()
        rows = [{"id": str(uuid.uuid4()), "content": t, "metadata": m, "embedding": v}
                for t, m, v in zip(texts, metadatas, vecs)]
        self.client.table("documents").insert(rows).execute()
        return [r["id"] for r in rows]

    def search(self, query: str, k: int, where: dict | None = None) -> list[dict[str, Any]]:
        qv = embed_texts([query])[0].tolist()
        res = self.client.rpc("match_documents", {"query_embedding": qv, "match_count": k,
                                                  "filter": where or {}}).execute()
        return [{"id": r["id"], "text": r["content"], "metadata": r["metadata"],
                 "score": round(r["similarity"], 4)} for r in res.data]

    def documents(self) -> list[dict]:
        res = self.client.table("documents").select("metadata").execute()
        docs: dict[str, dict] = {}
        for r in res.data:
            m = r["metadata"]
            d = docs.setdefault(m["doc_id"], {"doc_id": m["doc_id"], "source": m["source"],
                                              "category": m.get("category", ""), "chunks": 0})
            d["chunks"] += 1
        return list(docs.values())

    def all_chunks(self) -> list[dict]:
        import json

        rows, page = [], 1000
        while True:
            res = (self.client.table("documents").select("id,content,metadata,embedding").order("id")
                   .range(len(rows), len(rows) + page - 1).execute())
            rows += res.data
            if len(res.data) < page:
                break
        return [{"id": r["id"], "text": r["content"], "metadata": r["metadata"],
                 "embedding": json.loads(r["embedding"]) if isinstance(r["embedding"], str) else r["embedding"]}
                for r in rows]

    def delete_doc(self, doc_id: str) -> None:
        self.client.table("documents").delete().eq("metadata->>doc_id", doc_id).execute()

    def count(self) -> int:
        return self.client.table("documents").select("id", count="exact").execute().count or 0


_store = None


def get_vector_store():
    global _store
    if _store is None:
        s = get_settings()
        _store = SupabaseStore() if s.vector_store == "supabase" and s.supabase_url else ChromaStore()
    return _store
