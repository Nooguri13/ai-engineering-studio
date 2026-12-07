import { useState } from 'react'
import { Brain, KeyRound, Loader2, Mail } from 'lucide-react'
import { supabase } from '../auth'

export default function Login() {
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [mode, setMode] = useState<'signin' | 'signup'>('signin')
  const [busy, setBusy] = useState(false)
  const [msg, setMsg] = useState<{ ok: boolean; text: string } | null>(null)
  const sb = supabase()!

  const run = async (fn: () => Promise<{ error: { message: string } | null }>, ok?: string) => {
    setBusy(true); setMsg(null)
    const { error } = await fn()
    setBusy(false)
    if (error) setMsg({ ok: false, text: error.message })
    else if (ok) setMsg({ ok: true, text: ok })
  }
  const submit = (e: React.FormEvent) => {
    e.preventDefault()
    if (mode === 'signin') run(() => sb.auth.signInWithPassword({ email, password }))
    else run(() => sb.auth.signUp({ email, password, options: { emailRedirectTo: location.origin } }),
      'Check your inbox to confirm your email, then sign in.')
  }
  const input = 'w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-sm outline-none focus:border-indigo-500'

  return (
    <div className="flex min-h-screen items-center justify-center p-6">
      <div className="w-full max-w-sm rounded-2xl border border-slate-800 bg-slate-950 p-6">
        <div className="mb-5 flex items-center gap-2">
          <Brain className="h-7 w-7 text-indigo-400" />
          <div>
            <div className="font-semibold">AI Engineering Studio</div>
            <div className="text-xs text-slate-400">Sign in to get your own private workspace</div>
          </div>
        </div>
        <form onSubmit={submit} className="space-y-3">
          <input className={input} type="email" required placeholder="you@example.com" autoComplete="email"
            aria-label="Email" value={email} onChange={(e) => setEmail(e.target.value)} />
          <input className={input} type="password" required minLength={6} placeholder="Password" aria-label="Password"
            autoComplete={mode === 'signin' ? 'current-password' : 'new-password'}
            value={password} onChange={(e) => setPassword(e.target.value)} />
          <button disabled={busy} className="flex w-full items-center justify-center gap-2 rounded-lg bg-indigo-600 py-2 text-sm font-medium hover:bg-indigo-500 disabled:opacity-50">
            {busy && <Loader2 className="h-4 w-4 animate-spin" />}{mode === 'signin' ? 'Sign in' : 'Create account'}
          </button>
        </form>
        <div className="mt-3 grid grid-cols-2 gap-2">
          <button type="button" disabled={busy || !email}
            onClick={() => run(() => sb.auth.signInWithOtp({ email, options: { emailRedirectTo: location.origin } }),
              'Magic link sent. Open it on this device.')}
            className="flex items-center justify-center gap-1.5 rounded-lg border border-slate-700 py-2 text-xs hover:bg-slate-800 disabled:opacity-50">
            <Mail className="h-3.5 w-3.5" />Email me a link
          </button>
          <button type="button" disabled={busy}
            onClick={() => run(() => sb.auth.signInWithOAuth({ provider: 'github', options: { redirectTo: location.origin } }))}
            className="flex items-center justify-center gap-1.5 rounded-lg border border-slate-700 py-2 text-xs hover:bg-slate-800 disabled:opacity-50">
            <KeyRound className="h-3.5 w-3.5" />GitHub
          </button>
        </div>
        {msg && <p role="status" className={`mt-3 text-xs ${msg.ok ? 'text-emerald-400' : 'text-red-400'}`}>{msg.text}</p>}
        <p className="mt-4 text-center text-xs text-slate-400">
          {mode === 'signin' ? 'No account? ' : 'Have an account? '}
          <button type="button" className="text-indigo-300 hover:underline"
            onClick={() => { setMode(mode === 'signin' ? 'signup' : 'signin'); setMsg(null) }}>
            {mode === 'signin' ? 'Create one' : 'Sign in'}
          </button>
        </p>
      </div>
    </div>
  )
}
