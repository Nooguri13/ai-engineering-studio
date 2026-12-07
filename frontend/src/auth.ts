import { createClient, type Session, type SupabaseClient } from '@supabase/supabase-js'

export type AuthConfig = { enabled: boolean; supabase_url: string | null; anon_key: string | null }

let client: SupabaseClient | null = null
let token: string | null = null

/** Reads the backend's auth settings and, when sign-in is required, restores the Supabase session. */
export async function initAuth(onSession: (s: Session | null) => void): Promise<AuthConfig> {
  const cfg: AuthConfig = await fetch('/api/auth/config').then((r) => r.json())
    .catch(() => ({ enabled: false, supabase_url: null, anon_key: null }))
  if (cfg.enabled && cfg.supabase_url && cfg.anon_key) {
    // PKCE: a sign-in callback only completes in the browser that started it (no login CSRF via crafted links).
    client = createClient(cfg.supabase_url, cfg.anon_key, { auth: { flowType: 'pkce' } })
    const { data } = await client.auth.getSession()
    token = data.session?.access_token ?? null
    onSession(data.session)
    client.auth.onAuthStateChange((_event, s) => { token = s?.access_token ?? null; onSession(s) })
  }
  return cfg
}

export const supabase = () => client

// Every page talks to the backend with plain fetch, so attach the access token to same-origin /api calls here.
const nativeFetch = window.fetch.bind(window)
window.fetch = (input: RequestInfo | URL, init?: RequestInit) => {
  const raw = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url
  const url = new URL(raw, location.href)
  if (token && url.origin === location.origin && url.pathname.startsWith('/api/')) {
    const headers = new Headers(init?.headers ?? (input instanceof Request ? input.headers : undefined))
    if (!headers.has('Authorization')) headers.set('Authorization', `Bearer ${token}`)
    init = { ...init, headers }
  }
  return nativeFetch(input, init)
}

/** WebSocket subprotocols that carry the token (browsers can't set headers on WebSockets). */
export const accessToken = () => token

export const wsProtocols = () => (token ? [`bearer.${token}`] : [])
