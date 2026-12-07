export type ModelInfo = { id: string; provider: string; name: string; description: string }
export type Usage = {
  model: string; provider: string; input_tokens: number; output_tokens: number; cost_usd: number; latency_ms: number
}
export type Hit = { id: string; text: string; score: number; metadata: { source: string; category?: string; chunk?: number } }

async function handle<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let msg = res.statusText
    try { msg = (await res.json()).detail ?? msg } catch { /* ignore */ }
    throw new Error(msg)
  }
  return res.json() as Promise<T>
}

export const api = {
  get: <T,>(path: string) => fetch(`/api${path}`).then((r) => handle<T>(r)),
  post: <T,>(path: string, body?: unknown) =>
    fetch(`/api${path}`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body ?? {}),
    }).then((r) => handle<T>(r)),
  form: <T,>(path: string, form: FormData) => fetch(`/api${path}`, { method: 'POST', body: form }).then((r) => handle<T>(r)),
  del: <T,>(path: string) => fetch(`/api${path}`, { method: 'DELETE' }).then((r) => handle<T>(r)),
}

/** Consume a Server-Sent Events stream from a POST endpoint. */
export async function streamSSE(path: string, body: unknown, on: (event: string, data: unknown) => void, signal?: AbortSignal) {
  const res = await fetch(`/api${path}`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body), signal,
  })
  if (!res.ok || !res.body) throw new Error(`Request failed: ${res.status}`)
  const reader = res.body.getReader()
  const decoder = new TextDecoder()
  let buf = ''
  for (;;) {
    const { value, done } = await reader.read()
    if (done) break
    buf += decoder.decode(value, { stream: true })
    const parts = buf.split('\n\n')
    buf = parts.pop() ?? ''
    for (const part of parts) {
      const ev = /^event: (.*)$/m.exec(part)?.[1] ?? 'message'
      const data = /^data: (.*)$/m.exec(part)?.[1]
      if (data !== undefined) on(ev, JSON.parse(data))
    }
  }
}

export const fmtUSD = (v: number) => (v === 0 ? '$0' : v < 0.01 ? `$${v.toFixed(6)}` : `$${v.toFixed(2)}`)
