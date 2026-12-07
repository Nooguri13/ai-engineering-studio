# Retrieval-Augmented Generation (RAG) and Embeddings

Retrieval-Augmented Generation (RAG) is a technique that improves the answers of a large language model (LLM) by retrieving relevant information from an external knowledge base and adding it to the prompt. Instead of relying only on what the model memorized during pre-training, RAG grounds the answer in up-to-date, private, or domain-specific documents. This reduces hallucinations and allows the model to cite its sources.

## How a RAG pipeline works

1. **Ingestion**: documents (PDFs, web pages, notes) are loaded and cleaned.
2. **Chunking**: long documents are split into overlapping chunks, typically 300-1000 characters, so that each piece fits into the context window and stays focused on one idea. A recursive character splitter tries to split on paragraphs first, then sentences, then words.
3. **Embedding**: each chunk is converted into a dense vector (an embedding) by an embedding model such as `all-MiniLM-L6-v2` (384 dimensions, open source on Hugging Face) or OpenAI `text-embedding-3-small` (1536 dimensions).
4. **Indexing**: vectors are stored in a vector database such as Chroma, Pinecone, Weaviate, Milvus, or Postgres with the pgvector extension (used by Supabase).
5. **Retrieval**: the user question is embedded with the same model and the nearest chunks are found using cosine similarity, usually with an approximate nearest neighbor index like HNSW.
6. **Generation**: the retrieved chunks are inserted into a prompt template and the LLM produces an answer that cites them.

## What is an embedding?

An embedding is a list of numbers that represents the meaning of a piece of text. Texts with similar meaning have vectors that point in similar directions, so their cosine similarity is close to 1. Embeddings power semantic search, clustering, recommendation systems, classification and anomaly detection.

## Common improvements

- Hybrid search that combines keyword search (BM25) with vector search.
- Re-ranking retrieved chunks with a cross-encoder model.
- Metadata filtering, for example only searching documents in the "finance" category.
- Query rewriting and multi-query retrieval.
- Evaluating retrieval quality with metrics like recall@k and answer faithfulness.
