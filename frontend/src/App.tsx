import { useCallback, useEffect, useState } from 'react'
import {
  AudioLines, AudioWaveform, Bot, Brain, Calculator, Database, FlaskConical, ImageIcon, LayoutDashboard, Network, Puzzle, ShieldAlert, ShieldCheck, SlidersHorizontal, Sparkles, Swords, Tags, Layers, GitFork, Table2, TrendingUp, Activity, Gauge, Users, LogOut, Boxes, FileCode2, Microscope, Skull, MousePointerClick, Braces, ScanText, GraduationCap, HeartHandshake,
} from 'lucide-react'
import type { Session } from '@supabase/supabase-js'
import { api } from './api'
import { initAuth, supabase, type AuthConfig } from './auth'
import Login from './pages/Login'
import { SystemContext, type SystemInfo } from './useSystem'
import Dashboard from './pages/Dashboard'
import KnowledgeBase from './pages/KnowledgeBase'
import VoiceAssistant from './pages/VoiceAssistant'
import RealtimeVoice from './pages/RealtimeVoice'
import ModelArena from './pages/ModelArena'
import PromptLab from './pages/PromptLab'
import Agent from './pages/Agent'
import MultiAgent from './pages/MultiAgent'
import BrowserAgent from './pages/BrowserAgent'
import Classifier from './pages/Classifier'
import Recommendations from './pages/Recommendations'
import TwoTower from './pages/TwoTower'
import Anomaly from './pages/Anomaly'
import Forecasting from './pages/Forecasting'
import Costs from './pages/Costs'
import EmbeddingMap from './pages/EmbeddingMap'
import Evaluation from './pages/Evaluation'
import FineTuning from './pages/FineTuning'
import Distillation from './pages/Distillation'
import PreferenceTuning from './pages/PreferenceTuning'
import Multimodal from './pages/Multimodal'
import BrowserExtension from './pages/BrowserExtension'
import AdvancedRAG from './pages/AdvancedRAG'
import GraphRAG from './pages/GraphRAG'
import CodeRAG from './pages/CodeRAG'
import TextToSQL from './pages/TextToSQL'
import LLMOps from './pages/LLMOps'
import Optimization from './pages/Optimization'
import Interpretability from './pages/Interpretability'
import RedTeam from './pages/RedTeam'
import StructuredOutputs from './pages/StructuredOutputs'
import DocumentAI from './pages/DocumentAI'

const PAGES = [
  { id: 'dashboard', label: 'Dashboard', icon: LayoutDashboard, el: Dashboard, group: 'Overview' },
  { id: 'rag', label: 'RAG Knowledge Base', icon: Database, el: KnowledgeBase, group: 'Generative AI' },
  { id: 'advanced-rag', label: 'Advanced RAG', icon: Layers, el: AdvancedRAG, group: 'Generative AI' },
  { id: 'graphrag', label: 'GraphRAG', icon: GitFork, el: GraphRAG, group: 'Generative AI' },
  { id: 'code-rag', label: 'Code RAG', icon: FileCode2, el: CodeRAG, group: 'Generative AI' },
  { id: 'docai', label: 'Document AI', icon: ScanText, el: DocumentAI, group: 'Generative AI' },
  { id: 'embeddings', label: 'Embedding Explorer', icon: Network, el: EmbeddingMap, group: 'Generative AI' },
  { id: 'voice', label: 'Voice Assistant', icon: AudioLines, el: VoiceAssistant, group: 'Generative AI' },
  { id: 'vision', label: 'Multimodal', icon: ImageIcon, el: Multimodal, group: 'Generative AI' },
  { id: 'realtime', label: 'Realtime Voice Agent', icon: AudioWaveform, el: RealtimeVoice, group: 'Generative AI' },
  { id: 'agent', label: 'AI Agent', icon: Bot, el: Agent, group: 'Generative AI' },
  { id: 'extension', label: 'Browser Extension', icon: Puzzle, el: BrowserExtension, group: 'Generative AI' },
  { id: 'sql', label: 'Text-to-SQL', icon: Table2, el: TextToSQL, group: 'Generative AI' },
  { id: 'multiagent', label: 'Multi-agent + MCP', icon: Users, el: MultiAgent, group: 'Generative AI' },
  { id: 'browser-agent', label: 'Browser Agent', icon: MousePointerClick, el: BrowserAgent, group: 'Generative AI' },
  { id: 'arena', label: 'Model Arena', icon: Swords, el: ModelArena, group: 'LLM Engineering' },
  { id: 'prompts', label: 'Prompt Lab', icon: FlaskConical, el: PromptLab, group: 'LLM Engineering' },
  { id: 'costs', label: 'Cost Calculator', icon: Calculator, el: Costs, group: 'LLM Engineering' },
  { id: 'evals', label: 'Evals & Guardrails', icon: ShieldCheck, el: Evaluation, group: 'LLM Engineering' },
  { id: 'redteam', label: 'Red-teaming', icon: Skull, el: RedTeam, group: 'LLM Engineering' },
  { id: 'finetune', label: 'Fine-tuning Lab', icon: SlidersHorizontal, el: FineTuning, group: 'LLM Engineering' },
  { id: 'distill', label: 'Distillation', icon: GraduationCap, el: Distillation, group: 'LLM Engineering' },
  { id: 'dpo', label: 'Preference Tuning', icon: HeartHandshake, el: PreferenceTuning, group: 'LLM Engineering' },
  { id: 'llmops', label: 'LLMOps', icon: Activity, el: LLMOps, group: 'LLM Engineering' },
  { id: 'optimize', label: 'Model Optimization', icon: Gauge, el: Optimization, group: 'LLM Engineering' },
  { id: 'interp', label: 'Interpretability', icon: Microscope, el: Interpretability, group: 'LLM Engineering' },
  { id: 'structured', label: 'Structured Outputs', icon: Braces, el: StructuredOutputs, group: 'LLM Engineering' },
  { id: 'classify', label: 'Classification', icon: Tags, el: Classifier, group: 'Machine Learning' },
  { id: 'recs', label: 'Recommendations', icon: Sparkles, el: Recommendations, group: 'Machine Learning' },
  { id: 'two-tower', label: 'Two-tower Recommender', icon: Boxes, el: TwoTower, group: 'Machine Learning' },
  { id: 'anomaly', label: 'Anomaly Detection', icon: ShieldAlert, el: Anomaly, group: 'Machine Learning' },
  { id: 'forecast', label: 'Forecasting', icon: TrendingUp, el: Forecasting, group: 'Machine Learning' },
] as const

export default function App() {
  const [page, setPage] = useState<string>(() => location.hash.slice(1) || 'dashboard')
  const [system, setSystem] = useState<SystemInfo | null>(null)
  const [authCfg, setAuthCfg] = useState<AuthConfig | null>(null)
  const [session, setSession] = useState<Session | null>(null)
  useEffect(() => { initAuth(setSession).then(setAuthCfg) }, [])
  const signedIn = !!authCfg && (!authCfg.enabled || !!session)
  const refresh = useCallback(() => { api.get<SystemInfo>('/system').then(setSystem).catch(() => setSystem(null)) }, [])
  useEffect(() => { if (signedIn) refresh() }, [signedIn, session?.user.id, refresh])
  useEffect(() => { location.hash = page }, [page])
  const Current = (PAGES.find((p) => p.id === page) ?? PAGES[0]).el
  const groups = [...new Set(PAGES.map((p) => p.group))]

  if (!authCfg) return <div className="flex min-h-screen items-center justify-center text-sm text-slate-400">Loading…</div>
  if (!signedIn) return <Login />

  return (
    <SystemContext.Provider value={{ system, refresh }}>
      <div className="flex min-h-screen">
        <aside className="sticky top-0 flex h-screen w-64 shrink-0 flex-col border-r border-slate-800 bg-slate-950 p-4">
          <div className="mb-6 flex items-center gap-2 px-2">
            <Brain className="h-7 w-7 text-indigo-400" />
            <div>
              <div className="font-semibold leading-tight">AI Engineering</div>
              <div className="text-xs text-slate-400">Studio</div>
            </div>
          </div>
          <nav className="flex-1 space-y-4 overflow-y-auto">
            {groups.map((g) => (
              <div key={g}>
                <div className="mb-1 px-2 text-[11px] font-semibold uppercase tracking-wider text-slate-500">{g}</div>
                {PAGES.filter((p) => p.group === g).map(({ id, label, icon: Icon }) => (
                  <button key={id} onClick={() => setPage(id)}
                    className={`flex w-full items-center gap-2.5 rounded-lg px-2 py-1.5 text-sm ${page === id ? 'bg-indigo-600/20 text-indigo-200' : 'text-slate-300 hover:bg-slate-800/70'}`}>
                    <Icon className="h-4 w-4" />{label}
                  </button>
                ))}
              </div>
            ))}
          </nav>
          {session && (
            <div className="mt-4 flex items-center justify-between gap-2 rounded-lg border border-slate-800 p-2 text-xs text-slate-300">
              <span className="truncate" title={session.user.email}>{session.user.email ?? 'Signed in'}</span>
              <button onClick={() => supabase()?.auth.signOut()} aria-label="Sign out" title="Sign out"
                className="rounded p-1 text-slate-400 hover:bg-slate-800 hover:text-slate-200"><LogOut className="h-3.5 w-3.5" /></button>
            </div>
          )}
          <div className="mt-2 rounded-lg border border-slate-800 p-3 text-xs text-slate-400">
            {system ? (
              <>
                <div className="flex items-center gap-1.5"><span className="h-2 w-2 rounded-full bg-emerald-400" />Backend online</div>
                <div className="mt-1 truncate">LLM: {system.default_model.split(':').slice(1).join(':')}</div>
                <div className="truncate">Vector DB: {system.vector_store.backend} ({system.vector_store.chunks} chunks)</div>
              </>
            ) : (
              <div className="flex items-center gap-1.5"><span className="h-2 w-2 rounded-full bg-red-400" />Backend offline</div>
            )}
          </div>
        </aside>
        <main className="min-w-0 flex-1 p-8"><Current /></main>
      </div>
    </SystemContext.Provider>
  )
}
