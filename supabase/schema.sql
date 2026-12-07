-- Run in the Supabase SQL editor to use Supabase (Postgres + pgvector) as the vector store.
-- Dimension 384 matches sentence-transformers/all-MiniLM-L6-v2; use 1536 for OpenAI text-embedding-3-small.
create extension if not exists vector;

create table if not exists documents (
  id uuid primary key,
  content text not null,
  metadata jsonb not null default '{}',
  embedding vector(384)
);

-- Block anon/authenticated API roles; the backend uses the service-role key, which bypasses RLS.
alter table documents enable row level security;

-- With AUTH_MODE=supabase each chunk's metadata carries owner_id (the Supabase auth user id).
create index if not exists documents_owner_idx on documents ((metadata->>'owner_id'));
create index if not exists documents_embedding_idx on documents using hnsw (embedding vector_cosine_ops);

create or replace function match_documents(query_embedding vector(384), match_count int default 4, filter jsonb default '{}')
returns table (id uuid, content text, metadata jsonb, similarity float)
language sql stable as $$
  select id, content, metadata, 1 - (embedding <=> query_embedding) as similarity
  from documents
  where metadata @> filter
  order by embedding <=> query_embedding
  limit match_count;
$$;
