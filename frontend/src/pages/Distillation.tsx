import { useEffect, useRef, useState } from 'react'
import { FlaskConical, GraduationCap, Play, Square, Trash2 } from 'lucide-react'
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api, fmtUSD } from '../api'
import { ErrorBox, PageHeader, Spinner, Stat } from '../components/ui'

type Teacher = { id: string; name: string; description: string }
type Row = { text: string; label: string; topic: string; persona: string }
type TeacherEval = { accuracy: number; ms_per_ticket: number }
type GenJob = {
  id: string; name: string; teacher: string; status: string; phase: string; done: number; total: number; rows: Row[]
  dropped: Record<string, number>; dropped_samples: (Row & { reason: string })[]; teacher_eval: TeacherEval | null; teacher_eval_error: string | null
  cost_usd: number; error: string | null; elapsed_s: number; started: number
}
type Dataset = { name: string; teacher: string; rows: number; dropped: Record<string, number>; teacher_eval: TeacherEval | null; cost_usd: number }
type EvalRes = { accuracy: number; ms_per_example: number; samples: { prompt: string; expected: string; output: string; correct: boolean }[] }
type TrainJob = {
  id: string; name: string; base_model: string; status: string; phase: string; step: number; total_steps: number
  losses: { step: number; loss: number }[]; baseline: EvalRes | null; result: EvalRes | null; error: string | null
  params: { method?: string; dataset?: string; teacher?: string }; started: number; trainable_params: number; total_params: number
}

const LABEL_COLORS: Record<string, string> = { billing: 'text-amber-300', technical: 'text-sky-300', account: 'text-violet-300', feedback: 'text-emerald-300' }
const pct = (x: number) => `${Math.round(x * 100)}%`
const PARAMS: Record<string, string> = { 'HuggingFaceTB/SmolLM2-135M-Instruct': '135M', 'Qwen/Qwen2.5-0.5B-Instruct': '494M' }
const paramsOf = (id: string) => PARAMS[id.replace(/^local:/, '')] ?? (id.startsWith('builtin') ? '–' : 'not published')
const ticketOf = (prompt: string) => prompt.split('Ticket: ').pop()
const labelOf = (json: string) => { try { return JSON.parse(json).category ?? json } catch { return json } }

function usePoll<T extends { status: string }>(path: (id: string) => string, set: (j: T) => void, onError: (m: string) => void) {
  const timer = useRef<number | undefined>(undefined)
  useEffect(() => () => window.clearInterval(timer.current), [])
  return (id: string) => {
    window.clearInterval(timer.current)
    timer.current = window.setInterval(async () => {
      try {
        const j = await api.get<T>(path(id))
        set(j)
        if (!['queued', 'running'].includes(j.status)) window.clearInterval(timer.current)
      } catch (e) { onError((e as Error).message); window.clearInterval(timer.current) }
    }, 1500)
  }
}

export default function Distillation() {
  const [teachers, setTeachers] = useState<Teacher[]>([])
  const [students, setStudents] = useState<Record<string, string>>({})
  const [testCount, setTestCount] = useState(48)
  const [teacher, setTeacher] = useState('')
  const [perCat, setPerCat] = useState(8)
  const [labelCheck, setLabelCheck] = useState(false)
  const [evalTeacher, setEvalTeacher] = useState(true)
  const [setName, setSetName] = useState('synthetic-tickets')
  const [gen, setGen] = useState<GenJob | null>(null)
  const [datasets, setDatasets] = useState<Dataset[]>([])
  const [dataset, setDataset] = useState('')
  const [student, setStudent] = useState('HuggingFaceTB/SmolLM2-135M-Instruct')
  const [studentName, setStudentName] = useState('distilled-student')
  const [epochs, setEpochs] = useState(4)
  const [train, setTrain] = useState<TrainJob | null>(null)
  const [error, setError] = useState<string | null>(null)

  const loadDatasets = () => api.get<{ datasets: Dataset[] }>('/distill/datasets').then((r) => {
    setDatasets(r.datasets)
    setDataset((d) => (r.datasets.some((x) => x.name === d) ? d : r.datasets.at(-1)?.name ?? ''))
  }).catch((e) => setError(e.message))
  const pollGen = usePoll<GenJob>((id) => `/distill/generate/jobs/${id}`, (j) => { setGen(j); if (j.status === 'completed') loadDatasets() }, setError)
  const pollTrain = usePoll<TrainJob>((id) => `/finetune/jobs/${id}`, setTrain, setError)

  useEffect(() => {
    api.get<{ teachers: Teacher[]; students: Record<string, string>; test_tickets: number }>('/distill/info').then((r) => {
      setTeachers(r.teachers); setStudents(r.students); setTestCount(r.test_tickets)
      setTeacher(r.teachers.find((t) => !t.id.startsWith('builtin'))?.id ?? r.teachers[0]?.id ?? '')
    }).catch((e) => setError(e.message))
    loadDatasets()
    api.get<{ jobs: GenJob[] }>('/distill/generate/jobs').then((r) => {
      const last = r.jobs.sort((a, b) => b.started - a.started)[0]
      if (last) { setGen(last); if (['queued', 'running'].includes(last.status)) pollGen(last.id) }
    }).catch(() => {})
    api.get<{ jobs: TrainJob[] }>('/finetune/jobs').then((r) => {
      const last = r.jobs.filter((j) => j.params?.method === 'distill').sort((a, b) => b.started - a.started)[0]
      if (last) { setTrain(last); if (['queued', 'running'].includes(last.status)) pollTrain(last.id) }
    }).catch(() => {})
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const generate = async () => {
    setError(null)
    const overwrite = datasets.some((d) => d.name === setName)
    if (overwrite && !window.confirm(`Replace the existing dataset "${setName}"?`)) return
    try {
      const j = await api.post<GenJob>('/distill/generate', { name: setName, teacher, per_category: perCat, label_check: labelCheck, evaluate_teacher: evalTeacher, overwrite })
      setGen(j); pollGen(j.id)
    } catch (e) { setError((e as Error).message) }
  }
  const startTrain = async () => {
    setError(null)
    try {
      const j = await api.post<TrainJob>('/distill/train', { name: studentName, dataset, base_model: student, epochs })
      setTrain(j); pollTrain(j.id)
    } catch (e) { setError((e as Error).message) }
  }

  const genRunning = !!gen && ['queued', 'running'].includes(gen.status)
  const trainRunning = !!train && ['queued', 'running'].includes(train.status)
  const usedSet = datasets.find((d) => d.name === train?.params?.dataset)
  const llmTeacher = !teacher.startsWith('builtin')

  return (
    <div>
      <PageHeader title="Distillation & Synthetic Data"
        subtitle={`A large "teacher" model writes labelled training data and a small "student" model learns from it. Here the teacher writes support tickets for four categories, filters drop bad, duplicate and leaked rows, and a 135M student is LoRA-trained only on what is left. The student is then tested on ${testCount} real tickets it never saw, next to the teacher, so you can see how much of the teacher's skill moved into a model several times smaller and faster.`}
        concepts={['Knowledge distillation', 'Synthetic data', 'Teacher / student', 'Data filtering', 'Decontamination', 'LoRA', 'Held-out real test set', 'Inference cost']} />
      <ErrorBox error={error} />

      <div className="grid gap-4 lg:grid-cols-2">
        <div className="card space-y-3">
          <h2 className="flex items-center gap-2 font-medium"><FlaskConical className="h-4 w-4 text-indigo-300" />1. Teacher writes the training data</h2>
          <label className="block text-sm"><span className="label">Teacher model</span>
            <select className="input" value={teacher} onChange={(e) => setTeacher(e.target.value)}>
              {teachers.map((t) => <option key={t.id} value={t.id}>{t.name}</option>)}
            </select>
            <span className="text-xs text-slate-500">{teachers.find((t) => t.id === teacher)?.description}</span>
          </label>
          <div className="grid grid-cols-2 gap-3">
            <label className="block text-sm"><span className="label">Tickets per category: {perCat} (× 4)</span>
              <input type="range" min={2} max={20} value={perCat} onChange={(e) => setPerCat(+e.target.value)} className="w-full" /></label>
            <label className="block text-sm"><span className="label">Dataset name</span>
              <input className="input" value={setName} onChange={(e) => setSetName(e.target.value)} /></label>
          </div>
          <label className={`flex items-center gap-2 text-sm ${llmTeacher ? '' : 'opacity-50'}`} title="The teacher labels each ticket it wrote, without being told the intended category, and disagreements are dropped. This helps with a strong teacher; a small local teacher mislabels so many good tickets that the student ends up worse.">
            <input type="checkbox" checked={labelCheck} disabled={!llmTeacher} onChange={(e) => setLabelCheck(e.target.checked)} />Teacher double-checks each label</label>
          <label className={`flex items-center gap-2 text-sm ${llmTeacher ? '' : 'opacity-50'}`}>
            <input type="checkbox" checked={evalTeacher} disabled={!llmTeacher} onChange={(e) => setEvalTeacher(e.target.checked)} />Also score the teacher on the {testCount} real tickets</label>
          <p className="text-xs text-slate-500">Each generated ticket uses a different topic and customer persona for variety. Every model call counts toward your daily limit.</p>
          <div className="flex gap-2">
            <button className="btn" disabled={genRunning || !teacher || !setName} onClick={generate}><Play className="h-4 w-4" />Generate</button>
            {genRunning && <button className="btn-ghost" onClick={() => api.post(`/distill/generate/jobs/${gen!.id}/cancel`)}><Square className="h-4 w-4" />Cancel</button>}
          </div>
          {gen && (
            <div className="space-y-2 text-sm">
              <div className="flex justify-between text-xs text-slate-400"><span>{gen.phase}</span><span>{gen.done}/{gen.total} · {gen.elapsed_s}s · {fmtUSD(gen.cost_usd)}</span></div>
              <div className="h-1.5 rounded bg-slate-800"><div className="h-1.5 rounded bg-indigo-500 transition-all" style={{ width: `${gen.total ? (gen.done / gen.total) * 100 : 0}%` }} /></div>
              {gen.error && <p className="text-red-300">{gen.error}</p>}
              {gen.teacher_eval_error && <p className="text-amber-300">{gen.teacher_eval_error}</p>}
              <div className="flex flex-wrap gap-1.5 text-xs">
                <span className="chip bg-emerald-500/10 text-emerald-300">kept {gen.rows.length}</span>
                {Object.entries(gen.dropped).map(([k, v]) => <span key={k} className="chip bg-red-500/10 text-red-300">{k}: {v}</span>)}
              </div>
              <div className="max-h-56 overflow-y-auto rounded-lg bg-slate-900 p-2 text-xs">
                {gen.rows.map((r, i) => <div key={i} className="py-0.5"><span className={`mr-2 font-medium ${LABEL_COLORS[r.label]}`}>{r.label}</span>{r.text}</div>)}
                {gen.dropped_samples.map((r, i) => <div key={`d${i}`} className="py-0.5 text-slate-500 line-through" title={r.reason}><span className="mr-2">{r.label}</span>{r.text || '(empty)'}</div>)}
              </div>
            </div>
          )}
        </div>

        <div className="card space-y-3">
          <h2 className="flex items-center gap-2 font-medium"><GraduationCap className="h-4 w-4 text-indigo-300" />2. Student learns from it</h2>
          <label className="block text-sm"><span className="label">Synthetic dataset</span>
            <div className="flex gap-2">
              <select className="input" value={dataset} onChange={(e) => setDataset(e.target.value)}>
                {datasets.length === 0 && <option value="">Generate a dataset first</option>}
                {datasets.map((d) => <option key={d.name} value={d.name}>{d.name} · {d.rows} tickets · {d.teacher}</option>)}
              </select>
              {dataset && <button className="btn-ghost" title="Delete dataset" onClick={() => api.del(`/distill/datasets/${dataset}`).then(loadDatasets)}><Trash2 className="h-4 w-4" /></button>}
            </div>
          </label>
          <div className="grid grid-cols-3 gap-3">
            <label className="block text-sm"><span className="label">Student</span>
              <select className="input" value={student} onChange={(e) => setStudent(e.target.value)}>
                {Object.keys(students).map((s) => <option key={s} value={s}>{s.split('/')[1]}</option>)}
              </select></label>
            <label className="block text-sm"><span className="label">Epochs</span>
              <input type="number" className="input" min={1} max={10} value={epochs} onChange={(e) => setEpochs(+e.target.value)} /></label>
            <label className="block text-sm"><span className="label">Adapter name</span>
              <input className="input" value={studentName} onChange={(e) => setStudentName(e.target.value)} /></label>
          </div>
          <div className="flex gap-2">
            <button className="btn" disabled={trainRunning || !dataset || !studentName} onClick={startTrain}><Play className="h-4 w-4" />Train student</button>
            {trainRunning && <button className="btn-ghost" onClick={() => api.post(`/finetune/jobs/${train!.id}/cancel`)}><Square className="h-4 w-4" />Cancel</button>}
          </div>
          {train && (
            <div className="space-y-2 text-sm">
              <div className="flex justify-between text-xs text-slate-400"><span>{train.phase}</span><span>step {train.step}/{train.total_steps}</span></div>
              <div className="h-1.5 rounded bg-slate-800"><div className="h-1.5 rounded bg-indigo-500 transition-all" style={{ width: `${train.total_steps ? (train.step / train.total_steps) * 100 : 0}%` }} /></div>
              {trainRunning && train.phase.startsWith('Evaluating') && <Spinner label={`Classifying all ${testCount} real tickets…`} />}
              {train.error && <p className="text-red-300">{train.error}</p>}
              {train.losses.length > 0 && (
                <div className="h-36"><ResponsiveContainer><LineChart data={train.losses}>
                  <CartesianGrid stroke="#1e293b" /><XAxis dataKey="step" stroke="#64748b" fontSize={11} /><YAxis stroke="#64748b" fontSize={11} />
                  <Tooltip contentStyle={{ background: '#0f172a', border: '1px solid #334155' }} /><Line dataKey="loss" stroke="#818cf8" dot={false} />
                </LineChart></ResponsiveContainer></div>
              )}
            </div>
          )}
        </div>
      </div>

      {train?.baseline && (
        <div className="card mt-4 space-y-3">
          <h2 className="font-medium">3. Teacher vs student on {testCount} real tickets</h2>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="text-xs text-slate-400"><tr><th className="py-1">Model</th><th>Parameters</th><th>Accuracy</th><th>Time per ticket</th><th>Trained on</th></tr></thead>
              <tbody>
                <tr><td className="py-1">Teacher: {train.params.teacher}</td><td>{paramsOf(train.params.teacher ?? '')}</td>
                  <td>{usedSet?.teacher_eval ? pct(usedSet.teacher_eval.accuracy) : '–'}</td><td>{usedSet?.teacher_eval ? `${usedSet.teacher_eval.ms_per_ticket} ms` : '–'}</td><td>–</td></tr>
                <tr><td className="py-1">Student before</td><td>{PARAMS[train.base_model]}</td><td>{pct(train.baseline.accuracy)}</td><td>{train.baseline.ms_per_example} ms</td><td>nothing</td></tr>
                <tr className="text-emerald-300"><td className="py-1">Student after distillation</td><td>{PARAMS[train.base_model]}</td><td>{train.result ? pct(train.result.accuracy) : '…'}</td>
                  <td>{train.result ? `${train.result.ms_per_example} ms` : '…'}</td><td>{usedSet ? `${usedSet.rows} synthetic tickets, 0 real` : 'synthetic tickets'}</td></tr>
              </tbody>
            </table>
          </div>
          <p className="text-xs text-slate-500">Accuracy means the reply is exactly the expected JSON, such as {'{"category": "billing"}'}. The teacher is scored by the category word it names, so it isn't penalised for formatting. Synthetic data generation cost {fmtUSD(usedSet?.cost_usd ?? 0)}; the student then answers for free on CPU.</p>
          {train.result && (
            <div className="grid gap-3 sm:grid-cols-3">
              <Stat label="Accuracy gain" value={`${pct(train.baseline.accuracy)} → ${pct(train.result.accuracy)}`} />
              <Stat label="Trainable params" value={train.total_params ? `${(train.trainable_params / 1e6).toFixed(2)}M of ${(train.total_params / 1e6).toFixed(0)}M` : '–'} />
              <Stat label="Real tickets used for training" value="0" />
            </div>
          )}
          {train.result && (
            <div className="max-h-72 overflow-y-auto">
              <table className="w-full text-left text-xs">
                <thead className="text-slate-400"><tr><th className="py-1">Real ticket</th><th>Expected</th><th>Before</th><th>After</th></tr></thead>
                <tbody>
                  {train.baseline.samples.map((s, i) => {
                    const a = train.result!.samples[i]
                    return (
                      <tr key={i} className="border-t border-slate-800 align-top">
                        <td className="py-1 pr-2">{ticketOf(s.prompt)}</td><td className="pr-2">{labelOf(s.expected)}</td>
                        <td className={`pr-2 ${s.correct ? 'text-emerald-300' : 'text-red-300'}`}>{s.output}</td>
                        <td className={a.correct ? 'text-emerald-300' : 'text-red-300'}>{a.output}</td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}
    </div>
  )
}
