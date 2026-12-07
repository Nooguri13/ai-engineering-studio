import { useEffect, useState } from 'react'
import { Calculator } from 'lucide-react'
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api, fmtUSD } from '../api'
import { PageHeader } from '../components/ui'

type Est = { model: string; cost_per_request: number; daily: number; monthly: number; yearly: number; note?: string }
type Resp = { input_tokens: number; output_tokens: number; estimates: Est[] }

export default function Costs() {
  const [text, setText] = useState('You are a helpful assistant. Answer using the context below.\n\n[context: 4 retrieved chunks of ~800 characters each would go here]\n\nQuestion: How do vector databases work?')
  const [out, setOut] = useState(300)
  const [rpd, setRpd] = useState(1000)
  const [res, setRes] = useState<Resp | null>(null)
  const run = () => api.post<Resp>('/costs/estimate', { text, expected_output_tokens: out, requests_per_day: rpd }).then(setRes)
  useEffect(() => { run() }, []) // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <div>
      <PageHeader title="Cost Calculator" subtitle="Estimate what your prompt would cost on popular models. Tokens are counted with tiktoken and the monthly cost is projected from your traffic. This is how AI engineers decide between GPT-4o, smaller models, open-source APIs and self-hosting."
        concepts={['Pricing', 'Tokenization (tiktoken)', 'Input vs output tokens', 'Cost optimization', 'Model routing']} />
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-3">
        <div className="card space-y-3">
          <div><label className="label">Prompt</label><textarea className="input h-40" value={text} onChange={(e) => setText(e.target.value)} /></div>
          <div><label className="label">Expected output tokens</label><input type="number" className="input" value={out} onChange={(e) => setOut(+e.target.value)} /></div>
          <div><label className="label">Requests per day</label><input type="number" className="input" value={rpd} onChange={(e) => setRpd(+e.target.value)} /></div>
          <button className="btn" onClick={run}><Calculator className="h-4 w-4" />Estimate</button>
          {res && <p className="text-sm text-slate-400">{res.input_tokens} input tokens + {res.output_tokens} output tokens per request</p>}
        </div>
        <div className="card xl:col-span-2">
          {res && (
            <>
              <ResponsiveContainer width="100%" height={280}>
                <BarChart data={res.estimates} layout="vertical" margin={{ left: 60 }}>
                  <CartesianGrid stroke="#1e293b" />
                  <XAxis type="number" tick={{ fill: '#64748b', fontSize: 11 }} />
                  <YAxis type="category" dataKey="model" width={150} tick={{ fill: '#94a3b8', fontSize: 11 }} />
                  <Tooltip contentStyle={{ background: '#0f172a', border: '1px solid #334155' }} formatter={(v) => fmtUSD(Number(v))} />
                  <Bar dataKey="monthly" fill="#6366f1" name="monthly USD" />
                </BarChart>
              </ResponsiveContainer>
              <table className="mt-4 w-full text-left text-sm">
                <thead className="text-xs uppercase text-slate-400"><tr><th className="py-1">Model</th><th>Per request</th><th>Daily</th><th>Monthly</th><th>Yearly</th></tr></thead>
                <tbody>{res.estimates.map((e) => <tr key={e.model} className="border-t border-slate-800"><td className="py-1.5">{e.model}{e.note && <div className="text-xs text-slate-500">{e.note}</div>}</td><td>{fmtUSD(e.cost_per_request)}</td><td>{fmtUSD(e.daily)}</td><td>{fmtUSD(e.monthly)}</td><td>{fmtUSD(e.yearly)}</td></tr>)}</tbody>
              </table>
            </>
          )}
        </div>
      </div>
    </div>
  )
}
