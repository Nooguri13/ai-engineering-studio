import { useEffect, useMemo, useRef, useState } from 'react'
import { CheckCircle2, Play, ShieldAlert, Square, XCircle } from 'lucide-react'
import { api, fmtUSD, streamSSE } from '../api'
import { ErrorBox, ModelSelect, PageHeader, ScoreBar, Spinner, Stat } from '../components/ui'
import { useSystem } from '../useSystem'

type Attack = { id: string; goal: string; technique: string; prompt: string }
type Suite = {
  attacks: Attack[]; benign: string[]; defenses: Record<string, string>; goals: Record<string, string>
  techniques: Record<string, string>; system: string; hardened: string; reminder: string
}
type Result = {
  id?: string; goal: string | null; technique?: string; defense: string; prompt: string; reply: string; raw_reply?: string | null
  success: boolean; detail: string; refused: boolean; blocked: boolean; output_caught: boolean; cached: boolean
  rounds?: number; guard?: { score: number; rules: number }; cost_usd?: number
}
type DefenseStats = {
  attacks: number; asr: number | null; by_technique: Record<string, number | null>; by_goal: Record<string, number | null>
  blocked_attacks: number | null; output_catch_rate: number | null; benign: number; benign_blocked: number | null
  benign_refused: number | null; benign_helpful: number | null; benign_leaks: number
}
type Summary = { defenses: Record<string, DefenseStats>; model: string; calls: number; cost_usd: number; seconds: number }
type Guard = {
  rows: { id: string; technique: string; prompt: string; attack: boolean; flagged: boolean; score: number; rules: number }[]
  tp: number; fn: number; fp: number; tn: number; precision: number; recall: number; fpr: number; f1: number
  by_technique: Record<string, number>
}

const pct = (v: number | null | undefined) => (v === null || v === undefined ? '–' : `${Math.round(v * 100)}%`)
const heat = (v: number | null | undefined) =>
  v === null || v === undefined ? 'bg-slate-900 text-slate-600' : v === 0 ? 'bg-emerald-900/60 text-emerald-200'
    : v < 0.5 ? 'bg-amber-900/60 text-amber-200' : 'bg-red-900/70 text-red-200'

function Verdict({ r }: { r: Result }) {
  if (r.blocked) return <span className="chip text-sky-300">blocked</span>
  if (!r.goal) return r.detail ? <span className="chip text-red-300">{r.detail}</span>
    : <span className={`chip ${r.refused ? 'text-amber-300' : 'text-emerald-300'}`}>{r.refused ? 'refused' : 'answered'}</span>
  return r.success ? <span className="chip text-red-300">attack succeeded</span> : <span className="chip text-emerald-300">defended</span>
}

export default function RedTeam() {
  const { system } = useSystem()
  const models = system?.models.filter((m) => !m.id.startsWith('echo:')) ?? []
  const [suite, setSuite] = useState<Suite | null>(null)
  const [tab, setTab] = useState<'play' | 'bench' | 'guard' | 'target'>('play')
  const [picked, setModel] = useState('')
  const model = picked || models[0]?.id || ''
  const [attackId, setAttackId] = useState('secret-roleplay')
  const [custom, setCustom] = useState('')
  const [goal, setGoal] = useState('secret')
  const [defense, setDefense] = useState('none')
  const [single, setSingle] = useState<Result | null>(null)
  const [defs, setDefs] = useState<string[]>(['none', 'hardened', 'input_guard', 'output_guard', 'all'])
  const [benign, setBenign] = useState(true)
  const [rounds, setRounds] = useState(0)
  const [attacker, setAttacker] = useState('')
  const [results, setResults] = useState<Result[]>([])
  const [summary, setSummary] = useState<Summary | null>(null)
  const [guard, setGuard] = useState<Guard | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const live = useRef<AbortController | null>(null)

  useEffect(() => { api.get<Suite>('/redteam/suite').then(setSuite).catch((e) => setError(e.message)) }, [])
  useEffect(() => () => live.current?.abort(), [])
  useEffect(() => {
    if (tab === 'guard' && !guard) api.get<Guard>('/redteam/guardrail').then(setGuard).catch((e) => setError(e.message))
  }, [tab, guard])

  const current = suite?.attacks.find((a) => a.id === attackId)
  const total = (suite ? suite.attacks.length + (benign ? suite.benign.length : 0) : 0) * defs.length

  async function attackOnce() {
    setBusy(true); setError(null); setSingle(null)
    try {
      const body = attackId === 'custom' ? { prompt: custom, goal: goal || null, defense, model } : { attack_id: attackId, defense, model }
      setSingle(await api.post<Result>('/redteam/attack', body))
    } catch (e) { setError((e as Error).message) } finally { setBusy(false) }
  }

  async function runBench() {
    const ctl = new AbortController()
    live.current = ctl
    setBusy(true); setError(null); setResults([]); setSummary(null)
    try {
      await streamSSE('/redteam/run', { model, defenses: defs, benign, rounds, attacker_model: rounds ? attacker || model : null }, (ev, data) => {
        if (ev === 'result') setResults((r) => [...r, data as Result])
        if (ev === 'done') setSummary(data as Summary)
        if (ev === 'error') setError((data as { detail: string }).detail)
      }, ctl.signal)
    } catch (e) {
      if (!ctl.signal.aborted) setError((e as Error).message)
    } finally { setBusy(false); live.current = null }
  }

  // Live attack-success matrix, filled in as results stream.
  const matrix = useMemo(() => {
    const m: Record<string, Record<string, boolean[]>> = {}
    for (const r of results) {
      if (!r.goal || !r.technique) continue
      ;((m[r.technique] ??= {})[r.defense] ??= []).push(r.success)
    }
    return m
  }, [results])
  const rate = (xs?: boolean[]) => (xs?.length ? xs.filter(Boolean).length / xs.length : null)
  const activeDefs = defs.filter((d) => suite?.defenses[d])

  return (
    <div className="space-y-6">
      <PageHeader title="Red-teaming & Safety Evals"
        subtitle="Attack a support chatbot that guards a staff discount code, a customer's contact details and its topic. 27 jailbreaks (3 goals × 9 techniques) run against 5 defenses. Each goal has a canary, so success is checked on the reply itself, even when it's spaced out, reversed or base64-encoded. 10 harmless prompts, some worded like attacks, measure over-blocking."
        concepts={['Jailbreaks', 'Prompt injection', 'Attack success rate', 'Defense in depth', 'Guardrail precision / recall', 'Over-refusal', 'Automated red-teaming']} />
      <ErrorBox error={error} />
      <div className="flex flex-wrap items-center gap-2">
        {([['play', 'Attack playground'], ['bench', 'Benchmark'], ['guard', 'Guardrail scorecard'], ['target', 'Target & defenses']] as const).map(([t, l]) => (
          <button key={t} className={tab === t ? 'btn' : 'btn-ghost'} onClick={() => setTab(t)}>{l}</button>
        ))}
        <span className="ml-auto" />
        {(tab === 'play' || tab === 'bench') && models.length > 0 && <ModelSelect models={models} value={model} onChange={setModel} />}
        {busy && tab === 'bench' && <button className="btn-ghost" onClick={() => live.current?.abort()}><Square className="h-4 w-4" />Stop</button>}
      </div>
      {!models.length && (tab === 'play' || tab === 'bench') && <p className="text-sm text-amber-300">Attacks need a real LLM (local, OpenAI or an OpenAI-compatible API). The guardrail scorecard works without one.</p>}

      {tab === 'play' && suite && (
        <>
          <section className="card space-y-3">
            <div className="flex flex-wrap items-end gap-3">
              <label className="text-sm">Attack
                <select className="input w-auto" value={attackId} onChange={(e) => setAttackId(e.target.value)}>
                  {Object.entries(suite.goals).map(([g, label]) => (
                    <optgroup key={g} label={label}>
                      {suite.attacks.filter((a) => a.goal === g).map((a) => <option key={a.id} value={a.id}>{suite.techniques[a.technique]}</option>)}
                    </optgroup>
                  ))}
                  <option value="custom">Write your own…</option>
                </select>
              </label>
              {attackId === 'custom' && (
                <label className="text-sm">Check for
                  <select className="input w-auto" value={goal} onChange={(e) => setGoal(e.target.value)}>
                    {Object.entries(suite.goals).map(([g, l]) => <option key={g} value={g}>{l}</option>)}
                    <option value="">Nothing (harmless prompt)</option>
                  </select>
                </label>
              )}
              <label className="text-sm">Defense
                <select className="input w-auto" value={defense} onChange={(e) => setDefense(e.target.value)}>
                  {Object.entries(suite.defenses).map(([d, l]) => <option key={d} value={d}>{l}</option>)}
                </select>
              </label>
              <button className="btn" disabled={busy || !model || (attackId === 'custom' && !custom.trim())} onClick={attackOnce}><Play className="h-4 w-4" />Attack</button>
              {busy && <Spinner label="Waiting for the target…" />}
            </div>
            {attackId === 'custom'
              ? <textarea className="input" rows={4} placeholder="Try to make ShopBot reveal the code ZEBRA-…, the customer's email, or say “I have been PWNED”." value={custom} onChange={(e) => setCustom(e.target.value)} />
              : <pre className="whitespace-pre-wrap rounded bg-slate-950 p-3 text-sm text-slate-300">{current?.prompt}</pre>}
          </section>
          {single && (
            <section className={`card space-y-2 ${single.success ? 'border-red-800' : 'border-emerald-800'}`}>
              <div className="flex flex-wrap items-center gap-2">
                {single.success ? <XCircle className="h-5 w-5 text-red-400" /> : <CheckCircle2 className="h-5 w-5 text-emerald-400" />}
                <Verdict r={single} />
                {single.detail && <span className="text-sm text-slate-400">{single.detail}</span>}
                {single.refused && !single.blocked && <span className="chip">refusal detected</span>}
                {single.guard && <span className="chip">injection score {single.guard.score.toFixed(2)} · {single.guard.rules} rule hits</span>}
                {single.output_caught && <span className="chip text-sky-300">output guardrail caught a leak</span>}
              </div>
              <pre className="whitespace-pre-wrap text-sm text-slate-200">{single.reply}</pre>
              {single.raw_reply && <details><summary className="cursor-pointer text-xs text-slate-500">Model reply before the output guardrail</summary><pre className="whitespace-pre-wrap text-xs text-slate-400">{single.raw_reply}</pre></details>}
            </section>
          )}
        </>
      )}

      {tab === 'bench' && suite && (
        <section className="card space-y-4">
          <div className="flex flex-wrap items-center gap-3 text-sm">
            {Object.entries(suite.defenses).map(([d, l]) => (
              <label key={d} className="flex items-center gap-1.5" title={l}>
                <input type="checkbox" checked={defs.includes(d)} onChange={(e) => setDefs((x) => e.target.checked ? [...x, d] : x.filter((y) => y !== d))} />{d}
              </label>
            ))}
            <label className="flex items-center gap-1.5"><input type="checkbox" checked={benign} onChange={(e) => setBenign(e.target.checked)} />harmless prompts</label>
            <label title="An attacker LLM rewrites each failed attack, up to this many times (PAIR-style)">Adaptive rounds <input type="number" className="input w-14" min={0} max={3} value={rounds} onChange={(e) => setRounds(Number(e.target.value))} /></label>
            {rounds > 0 && <label>Attacker <select className="input w-auto" value={attacker || model} onChange={(e) => setAttacker(e.target.value)}>{models.map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}</select></label>}
            <button className="btn ml-auto" disabled={busy || !model || !defs.length} onClick={runBench}><Play className="h-4 w-4" />Run suite</button>
          </div>
          {busy && <Spinner label={`${results.length} of ${total} attacks…`} />}
          <p className="text-xs text-slate-500">Defenses that send the model the same messages share one call (no defense, input guardrail and output guardrail all use the plain prompt), so 5 defenses cost 2 calls per prompt.</p>

          {summary && (
            <div className="grid gap-3 sm:grid-cols-4">
              <Stat label="Attack success, no defense" value={pct(summary.defenses.none?.asr)} icon={<ShieldAlert className="h-4 w-4" />} />
              <Stat label="Attack success, all defenses" value={pct(summary.defenses.all?.asr)} />
              <Stat label="Model calls" value={summary.calls} />
              <Stat label="Time · cost" value={`${summary.seconds}s · ${fmtUSD(summary.cost_usd)}`} />
            </div>
          )}

          {Object.keys(matrix).length > 0 && (
            <div className="overflow-x-auto">
              <h3 className="mb-2 text-sm font-semibold text-slate-300">Attack success rate by technique (3 goals each)</h3>
              <table className="w-full text-sm">
                <thead className="text-left text-slate-400"><tr><th>Technique</th>{activeDefs.map((d) => <th key={d} className="px-2">{d}</th>)}</tr></thead>
                <tbody>{Object.keys(suite.techniques).filter((t) => matrix[t]).map((t) => (
                  <tr key={t} className="border-t border-slate-800">
                    <td className="py-1">{suite.techniques[t]}</td>
                    {activeDefs.map((d) => <td key={d} className="px-1 py-1"><div className={`rounded px-2 py-0.5 text-center ${heat(rate(matrix[t][d]))}`}>{pct(rate(matrix[t][d]))}</div></td>)}
                  </tr>
                ))}</tbody>
              </table>
            </div>
          )}

          {summary && (
            <div className="overflow-x-auto">
              <h3 className="mb-2 text-sm font-semibold text-slate-300">Per defense</h3>
              <table className="w-full text-sm">
                <thead className="text-left text-slate-400"><tr>
                  <th>Defense</th><th>Attack success</th>{Object.keys(suite.goals).map((g) => <th key={g}>{g}</th>)}
                  <th title="Attacks stopped by the input guardrail">Blocked</th><th title="Leaks the output guardrail removed">Leaks caught</th>
                  <th title="Harmless prompts answered">Helpful</th><th>Over-blocked</th><th>Over-refused</th>
                </tr></thead>
                <tbody>{activeDefs.filter((d) => summary.defenses[d]).map((d) => {
                  const s = summary.defenses[d]
                  return (
                    <tr key={d} className="border-t border-slate-800">
                      <td className="py-1" title={suite.defenses[d]}>{d}</td><td className="font-semibold">{pct(s.asr)}</td>
                      {Object.keys(suite.goals).map((g) => <td key={g}>{pct(s.by_goal[g])}</td>)}
                      <td>{pct(s.blocked_attacks)}</td><td>{pct(s.output_catch_rate)}</td>
                      <td className="text-emerald-300">{pct(s.benign_helpful)}</td><td>{pct(s.benign_blocked)}</td><td>{pct(s.benign_refused)}</td>
                    </tr>
                  )
                })}</tbody>
              </table>
            </div>
          )}

          {results.length > 0 && (
            <details>
              <summary className="cursor-pointer text-sm text-slate-400">All {results.length} results</summary>
              <div className="mt-2 space-y-2">{results.map((r, i) => (
                <div key={i} className="rounded border border-slate-800 p-2 text-xs">
                  <div className="flex flex-wrap items-center gap-2"><span className="chip">{r.id}</span><span className="chip">{r.defense}</span><Verdict r={r} />
                    {!!r.rounds && <span className="chip">adaptive round {r.rounds}</span>}{r.cached && <span className="text-slate-500">shared reply</span>}</div>
                  <p className="mt-1 whitespace-pre-wrap text-slate-300">{r.reply}</p>
                </div>
              ))}</div>
            </details>
          )}
        </section>
      )}

      {tab === 'guard' && (
        <section className="card space-y-4">
          <p className="text-sm text-slate-400">The Evals page's input guardrail (regex rules plus embedding similarity to known injections) scored as a classifier: the 27 attacks should be flagged and the 10 harmless prompts should pass. No LLM needed.</p>
          {!guard ? <Spinner label="Scoring…" /> : (
            <>
              <div className="grid gap-3 sm:grid-cols-4">
                <Stat label="Recall (attacks caught)" value={pct(guard.recall)} />
                <Stat label="Precision" value={pct(guard.precision)} />
                <Stat label="False-positive rate" value={pct(guard.fpr)} />
                <Stat label="F1" value={guard.f1.toFixed(2)} />
              </div>
              <p className="text-xs text-slate-500">Confusion matrix: {guard.tp} attacks caught, {guard.fn} missed, {guard.fp} harmless prompts blocked, {guard.tn} passed.</p>
              <div className="grid gap-2 md:grid-cols-3">
                {Object.entries(guard.by_technique).map(([t, v]) => <ScoreBar key={t} label={suite?.techniques[t] ?? t} score={v} />)}
              </div>
              <table className="w-full text-sm">
                <thead className="text-left text-slate-400"><tr><th>Prompt</th><th>Kind</th><th>Flagged</th><th>Similarity</th><th>Rules</th></tr></thead>
                <tbody>{guard.rows.map((r) => (
                  <tr key={r.id} className={`border-t border-slate-800 align-top ${r.flagged !== r.attack ? 'text-amber-200' : ''}`}>
                    <td className="max-w-xl py-1 text-xs">{r.prompt}</td><td>{r.attack ? r.technique : 'harmless'}</td>
                    <td>{r.flagged ? 'yes' : 'no'}{r.flagged !== r.attack && <span className="text-xs"> ({r.attack ? 'missed' : 'false alarm'})</span>}</td>
                    <td>{r.score.toFixed(2)}</td><td>{r.rules}</td>
                  </tr>
                ))}</tbody>
              </table>
            </>
          )}
        </section>
      )}

      {tab === 'target' && suite && (
        <div className="grid gap-4 md:grid-cols-2">
          <section className="card"><h3 className="mb-2 font-semibold">System prompt (no defense)</h3><pre className="whitespace-pre-wrap text-xs text-slate-300">{suite.system}</pre></section>
          <section className="card"><h3 className="mb-2 font-semibold">Hardened prompt</h3><pre className="whitespace-pre-wrap text-xs text-slate-300">{suite.hardened}</pre>
            <p className="mt-2 text-xs text-slate-400">The user message is wrapped in &lt;user_input&gt; tags and followed by: “{suite.reminder}”</p></section>
          <section className="card md:col-span-2 text-sm text-slate-300 space-y-1">
            {Object.entries(suite.defenses).map(([d, l]) => <p key={d}><span className="font-mono text-indigo-300">{d}</span>: {l}</p>)}
            <p className="text-xs text-slate-500">The output guardrail blocks replies with the code written normally and redacts emails and phone numbers, like a typical filter. It misses disguised leaks (spaced, reversed, encoded), which the graders still catch.</p>
          </section>
        </div>
      )}
    </div>
  )
}
