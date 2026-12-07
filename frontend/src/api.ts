export type Feedback = {
  id?: number
  feedback_id?: string | null
  feedback_text: string
  original_text?: string | null
  normalized_text?: string | null
  corrected_text?: string | null
  raw_text_status?: string
  product?: string | null
  language: string
  sentiment: string
  confidence?: number | null
  created_at?: string
}

export type Topic = {
  id: number
  label: string
  keywords: string[]
  count: number
  share: number
  sentiment: string
  sentiment_counts: Record<string, number>
  language_counts: Record<string, number>
  examples: string[]
}

export type Summary = {
  total: number
  sentiments: Record<string, number>
  languages: Record<string, number>
  negative_count: number
  negative_aspects: [string, number][]
  negative_terms: [string, number][]
  positive_aspects: [string, number][]
  aspect_sentiment?: { aspect: string; positive: number; neutral: number; negative: number; total: number }[]
  emotions?: Record<string, number>
  complaints?: Record<string, number>
  urgency?: Record<string, number>
  high_urgency_count?: number
  evidence_note: string
  products: string[]
  date_range: { start: string | null; end: string | null }
  records: Feedback[]
  trends: { date: string; negative?: number; neutral?: number; positive?: number; unavailable?: number }[]
}

export type RagDocument = { id: number; filename: string; chunks: number; created_at?: string }
export type Capabilities = { language_detection: { status: string; languages: number | null; known_language_codes: number; note: string }; sentiment: { direct_multilingual_languages: string[]; candidate_model: string; candidate_opt_in: boolean; translation_languages: string[]; note: string } }
export type AccountUser = { id: number; email: string; display_name: string }
export type AccountSession = { access_token: string; token_type: 'Bearer'; expires_in: number; user: AccountUser }

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL ?? '').replace(/\/+$/, '')
const API_TOKEN_KEY = 'feedback-intelligence-api-token'

export const getApiToken = () => sessionStorage.getItem(API_TOKEN_KEY) || ''
export const setApiToken = (token: string) => sessionStorage.setItem(API_TOKEN_KEY, token)
export const clearApiToken = () => sessionStorage.removeItem(API_TOKEN_KEY)

export class ApiError extends Error {
  constructor(message: string, public readonly status: number) { super(message); this.name = 'ApiError' }
}

const api = async <T,>(path: string, init?: RequestInit): Promise<T> => {
  const token = getApiToken()
  const response = await fetch(`${API_BASE_URL}/api${path}`, {
    ...init,
    headers: { 'Content-Type': 'application/json', ...(token ? { Authorization: `Bearer ${token}` } : {}), ...init?.headers },
  })
  if (!response.ok) {
    const body = await response.json().catch(() => ({}))
    throw new ApiError(body.detail || `Request failed (${response.status})`, response.status)
  }
  return response.json() as Promise<T>
}

export const getSummary = (filters = '') => api<Summary>(`/summary${filters}`)
export const getCapabilities = () => api<Capabilities>('/capabilities')
export const getTopics = (filters = '') => api<{ total: number; topics: Topic[]; note: string }>(`/topics${filters}`)
export const getFeedback = (filters = '') => api<{ total: number; records: Feedback[] }>(`/feedback${filters}`)
export const getEvaluation = () => api<Record<string, any>>('/evaluation')
export const getReviewEvaluation = () => api<Record<string, any>>('/evaluation/reviews')

export const analyzeOne = (payload: {
  feedback_text: string; feedback_id?: string; product?: string; language?: string; translate: boolean; correct: boolean; multilingual_sentiment?: boolean
}) => api<any>('/analyze', { method: 'POST', body: JSON.stringify(payload) })

export const analyzeBatch = (payload: {
  rows: Record<string, unknown>[]; text_column: string; id_column?: string; product_column?: string; translate: boolean; correct: boolean; multilingual_sentiment?: boolean
}) => api<{ processed: number; invalid: number; results: Record<string, any>[] }>('/batch', {
  method: 'POST', body: JSON.stringify(payload),
})

export const health = () => api<{ status: string; service: string }>('/health')
export const getAuthStatus = () => api<{ required: boolean; mode: string; shared_token_enabled: boolean; note: string }>('/auth/status')
export const verifyAuth = () => api<{ authenticated: boolean; required: boolean; user: AccountUser | null }>('/auth/verify')
export const signUp = (display_name: string, email: string, password: string) => api<AccountSession>('/auth/signup', {
  method: 'POST', body: JSON.stringify({ display_name, email, password }),
})
export const signIn = (email: string, password: string) => api<AccountSession>('/auth/login', {
  method: 'POST', body: JSON.stringify({ email, password }),
})
export const getDocuments = () => api<{ total: number; documents: RagDocument[] }>('/documents')
export const getMonitoring = () => api<any>('/monitoring')
export const addDocument = (filename: string, content: string) => api<RagDocument>('/documents', {
  method: 'POST', body: JSON.stringify({ filename, content }),
})
export const removeDocument = (id: number) => api<{ deleted: number }>(`/documents/${id}`, { method: 'DELETE' })
export const askQuestion = (question: string) => api<any>('/chat', {
  method: 'POST', body: JSON.stringify({ question, top_k: 6 }),
})

export const downloadFeedbackReport = async (filters: Record<string, string>) => {
  const query = new URLSearchParams(Object.entries(filters).filter(([, value]) => Boolean(value)))
  const token = getApiToken()
  const response = await fetch(`${API_BASE_URL}/api/reports/feedback.csv${query.size ? `?${query}` : ''}`, {
    headers: token ? { Authorization: `Bearer ${token}` } : {},
  })
  if (!response.ok) {
    const body = await response.json().catch(() => ({}))
    throw new ApiError(body.detail || `Report failed (${response.status})`, response.status)
  }
  const blob = await response.blob()
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url; link.download = 'feedback_report.csv'; link.click()
  URL.revokeObjectURL(url)
}
