"""Vector database layer: ChromaDB (local, default) or Supabase pgvector."""
import uuid
from typing import Any

from app.config import get_settings
from app.core.auth import user_scope
from app.providers.embeddings import embed_texts, get_embedder


def _owned(metadatas: list[dict]) -> list[dict]:
    uid = user_scope()
    return [{**m, "owner_id": uid} for m in metadatas] if uid else metadatas


def _chroma_where(where: dict | None) -> dict | None:
    uid = user_scope()
    if not uid:
        return where or None
    return {"$and": [{"owner_id": uid}, where]} if where else {"owner_id": uid}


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
        self.col.add(ids=ids, documents=texts, metadatas=_owned(metadatas), embeddings=vecs)
        return ids

    def search(self, query: str, k: int, where: dict | None = None) -> list[dict[str, Any]]:
        n = self.count()
        if n == 0:
            return []
        qv = embed_texts([query]).tolist()
        res = self.col.query(query_embeddings=qv, n_results=min(k, n), where=_chroma_where(where))
        return [
            {"id": i, "text": d, "metadata": m, "score": round(1 - dist, 4)}
            for i, d, m, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0])
        ]

    def documents(self) -> list[dict]:
        got = self.col.get(where=_chroma_where(None), include=["metadatas"])
        docs: dict[str, dict] = {}
        for m in got["metadatas"]:
            d = docs.setdefault(m["doc_id"], {"doc_id": m["doc_id"], "source": m["source"],
                                              "category": m.get("category", ""), "chunks": 0})
            d["chunks"] += 1
        return list(docs.values())

    def all_chunks(self) -> list[dict]:
        got = self.col.get(where=_chroma_where(None), include=["metadatas", "documents", "embeddings"])
        return [{"id": i, "text": d, "metadata": m, "embedding": e}
                for i, d, m, e in zip(got["ids"], got["documents"], got["metadatas"], got["embeddings"])]

    def delete_doc(self, doc_id: str) -> None:
        self.col.delete(where=_chroma_where({"doc_id": doc_id}))

    def count(self) -> int:
        if not user_scope():
            return self.col.count()
        return len(self.col.get(where=_chroma_where(None), include=[])["ids"])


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
                for t, m, v in zip(texts, _owned(metadatas), vecs)]
        self.client.table("documents").insert(rows).execute()
        return [r["id"] for r in rows]

    def search(self, query: str, k: int, where: dict | None = None) -> list[dict[str, Any]]:
        qv = embed_texts([query])[0].tolist()
        res = self.client.rpc("match_documents", {"query_embedding": qv, "match_count": k,
                                                  "filter": {**(where or {}), **self._mine()}}).execute()
        return [{"id": r["id"], "text": r["content"], "metadata": r["metadata"],
                 "score": round(r["similarity"], 4)} for r in res.data]

    def _all_rows(self, columns: str, page: int = 1000) -> list[dict]:
        """Every row, 1,000 at a time. Paging by id rather than offset means rows deleted meanwhile can't shift others out."""
        rows: list[dict] = []
        while True:
            q = self._scoped(self.client.table("documents").select(columns))
            if rows:
                q = q.gt("id", rows[-1]["id"])
            res = q.order("id").limit(page).execute()
            rows += res.data
            if len(res.data) < page:
                return rows

    def documents(self) -> list[dict]:
        rows = self._all_rows("id,metadata")
        docs: dict[str, dict] = {}
        for r in rows:
            m = r["metadata"]
            d = docs.setdefault(m["doc_id"], {"doc_id": m["doc_id"], "source": m["source"],
                                              "category": m.get("category", ""), "chunks": 0})
            d["chunks"] += 1
        return list(docs.values())

    def all_chunks(self) -> list[dict]:
        import json

        rows = self._all_rows("id,content,metadata,embedding")
        return [{"id": r["id"], "text": r["content"], "metadata": r["metadata"],
                 "embedding": json.loads(r["embedding"]) if isinstance(r["embedding"], str) else r["embedding"]}
                for r in rows]

    def delete_doc(self, doc_id: str) -> None:
        self._scoped(self.client.table("documents").delete().eq("metadata->>doc_id", doc_id)).execute()

    def count(self) -> int:
        return self._scoped(self.client.table("documents").select("id", count="exact")).execute().count or 0

    @staticmethod
    def _mine() -> dict:
        uid = user_scope()
        return {"owner_id": uid} if uid else {}

    @staticmethod
    def _scoped(q):
        uid = user_scope()
        return q.eq("metadata->>owner_id", uid) if uid else q


_store = None


def get_vector_store():
    global _store
    if _store is None:
        s = get_settings()
        _store = SupabaseStore() if s.vector_store == "supabase" and s.supabase_url else ChromaStore()
    return _store
