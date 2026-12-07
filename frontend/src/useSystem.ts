import { createContext, useContext } from 'react'
import type { ModelInfo } from './api'

export type SystemInfo = {
  default_model: string
  models: ModelInfo[]
  embedding: { model: string; provider: string }
  vector_store: { backend: string; chunks: number }
  storage: string
  integrations: Record<string, boolean>
}

export const SystemContext = createContext<{ system: SystemInfo | null; refresh: () => void }>({ system: null, refresh: () => {} })
export const useSystem = () => useContext(SystemContext)
