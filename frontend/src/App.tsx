import { FormEvent, useCallback, useEffect, useMemo, useState } from 'react'
import {
  Activity, AlertTriangle, ArrowRight, ArrowUpRight, Bell, BrainCircuit,
  Check, CheckCircle2, ChevronDown, ChevronRight, ClipboardList,
  Clock3, FileCheck2, FilePlus2, FileText, HeartPulse, LayoutDashboard, LogOut, Menu, Plus,
  Search, Settings2, ShieldCheck, Sparkles, Stethoscope, UserRound, Users, X, Upload,
  BookOpenCheck, FlaskConical, Server, LockKeyhole, FileSearch,
} from 'lucide-react'

type Provider = {
  provider: string
  label: string
  configured: boolean
  healthy: boolean
  free_policy_eligible: boolean
  models: string[]
  note: string
}
type ProviderResponse = { cost_policy: string; providers: Provider[] }
type ProviderTokenUsage = { provider: string; executions: number; runs_with_reported_tokens: number; input_tokens: number; output_tokens: number; total_tokens: number }
type TokenUsage = { executions: number; runs_with_reported_tokens: number; input_tokens: number; output_tokens: number; total_tokens: number; providers: ProviderTokenUsage[]; note: string }
type RouteResult = {
  provider: string
  model: string
  reason: string
  estimated_cost: string
  execution: string
  message: string
  fallbacks?: Array<{provider:string;model:string;reason:string}>
}
type ComparedRoute = { available: boolean; provider?: string; model?: string; reason: string; estimated_cost?: string }
type RouteComparison = { task: string; routes: { manual: ComparedRoute; automatic: ComparedRoute }; recommendation: string; recommendation_reason: string; comparison_basis: string; message: string }
type ExtractionRun = { execution_status: string; provider: string; model: string; routing_reason?: string; latency_ms: number | null; input_tokens: number | null; output_tokens: number | null; estimated_cost: string; valid_json: boolean; source_matched_facts: number; unmatched_facts: number; fact_count: number; output: Record<string, unknown> | null; error?: string; fallback_used?: boolean }
type ExtractionComparison = { task: string; question?: string | null; patient_record: Record<string, unknown>; sources: { documents: string[]; document_count: number; page_count: number }; same_input_used: boolean; manual: ExtractionRun; automatic: ExtractionRun; recommendation: string; recommendation_reason: string; comparison_basis: string }
type Patient = {
  id: number
  patient_code: string
  display_name: string
  date_of_birth: string | null
  notes: string | null
  created_at: string
}
type PatientDraft = { patient_code: string; display_name: string; date_of_birth: string; notes: string }
type Admission = { id: number; patient_id: number; admission_reference: string; department: string | null; admission_date: string | null; discharge_date: string | null; status: 'open' | 'discharged' | 'cancelled'; created_at: string }
type AdmissionDraft = { patient_id: string; admission_reference: string; department: string; admission_date: string }
type DocumentPage = { page_number: number; extracted_text: string; extraction_method: string; warning: string | null }
type ClinicalDocument = { id: number; patient_id: number; admission_id: number | null; original_filename: string; media_type: string; file_size: number; sha256: string; status: 'processed' | 'needs_ocr' | string; processing_message: string | null; created_at: string; pages?: DocumentPage[] }
type EvidenceCitation = { document_id: number; filename: string; patient_id: number; page_number: number; chunk_index: number; snippet: string; score: number; extraction_method: string }
type EvidenceResult = { patient_id: number; question: string; answer: string | null; no_answer: boolean; message: string; retrieval_mode: string; embedding_model: string; citations: EvidenceCitation[]; answer_mode?: string; model_provider?: string | null; model?: string | null; routing_reason?: string | null; latency_ms?: number | null; input_tokens?: number | null; output_tokens?: number | null; fallback_used?: boolean; estimated_cost?: string | null; execution_status?: string }
type AuthUser = { id: number; email: string; display_name: string; role: string; is_active: boolean; created_at: string }
type AuthToken = { access_token: string; token_type: string; expires_in: number; user: AuthUser }
type SummaryCitation = { source_type?: string; document_id: number | null; filename: string; page_number: number | null; chunk_index: number }
type SummaryStatement = { text: string; citations: SummaryCitation[] }
type SummaryContent = Record<string, SummaryStatement[] | string[] | string>
type DischargeSummary = { id: number; patient_id: number; admission_id: number | null; status: string; version: number; content: SummaryContent; verification: Array<{claim:string;category:string;status:string;note:string;execution_status?:string;model_provider?:string;model?:string;latency_ms?:number;input_tokens?:number|null;output_tokens?:number|null;fallback_used?:boolean;routing_reason?:string;estimated_cost?:string}>; generation_mode: string; generation_provider: string | null; generation_model: string | null; generation_reason: string | null; generation_latency_ms: number; generation_input_tokens: number | null; generation_output_tokens: number | null; generation_fallback_used: boolean; generation_cost_estimate: string; review_note: string | null; created_at: string }
type EvaluationCase = { test_id: string; description: string; expected: Record<string, unknown>; actual: Record<string, unknown>; status: 'PASS' | 'FAIL' | 'BLOCKED'; error_info?: string | null }
type VisionResult = { mode: string; architecture: string; predictions: Array<{label:string;score:number}>; gradcam_png_base64: string; limitations: string[] }

const configuredApi = import.meta.env.VITE_API_BASE_URL?.trim()
const isWrongDeployment = configuredApi && /^https?:\/\/(?:feedback-intelligence-api-r84w\.onrender\.com|localhost|127\.0\.0\.1)(?::\d+)?(?:\/|$)/i.test(configuredApi)
const API = (import.meta.env.PROD && (!configuredApi || isWrongDeployment)
  ? 'https://medguard-ai-api.onrender.com/api'
  : configuredApi || 'http://127.0.0.1:8000/api').replace(/\/$/, '')
const navItems = [
  { label: 'Overview', icon: LayoutDashboard, status: 'ready' },
  { label: 'Patients', icon: Users, status: 'ready' },
  { label: 'Admissions', icon: ClipboardList, status: 'ready' },
  { label: 'Documents', icon: FileText, status: 'ready' },
  { label: 'Evidence workspace', icon: Search, status: 'ready' },
  { label: 'Summary review', icon: FileCheck2, status: 'ready' },
  { label: 'Model routing', icon: BrainCircuit, status: 'ready' },
  { label: 'X-ray research', icon: Activity, status: 'ready' },
  { label: 'Evaluations', icon: FlaskConical, status: 'ready' },
  { label: 'Audit', icon: ShieldCheck, status: 'ready' },
]

const emptyDraft: PatientDraft = { patient_code: '', display_name: '', date_of_birth: '', notes: '' }
const emptyAdmission: AdmissionDraft = { patient_id: '', admission_reference: '', department: '', admission_date: '' }

function TokenUsagePanel({ accessToken }: { accessToken: string }) {
  const [usage, setUsage] = useState<TokenUsage | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const loadUsage = useCallback(async () => {
    if (!accessToken) { setUsage(null); return }
    setLoading(true)
    setError('')
    try {
      const response = await fetch(`${API}/ai/usage`, { headers: { Authorization: `Bearer ${accessToken}` } })
      const data = await response.json()
      if (!response.ok) throw new Error(data.detail || 'Could not load token usage.')
      setUsage(data as TokenUsage)
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Could not load token usage.')
    } finally { setLoading(false) }
  }, [accessToken])

  useEffect(() => {
    void loadUsage()
    const refresh = () => { void loadUsage() }
    window.addEventListener('medguard-ai-usage-updated', refresh)
    return () => window.removeEventListener('medguard-ai-usage-updated', refresh)
  }, [loadUsage])

  const number = (value: number) => new Intl.NumberFormat().format(value)
  return <article className="surface-card dedicated-card token-usage-card">
    <div className="section-heading"><div><div className="section-kicker">MODEL USAGE</div><h3>Token usage</h3><p>Saved model executions for your signed-in account.</p></div><button className="button button-outline" onClick={() => void loadUsage()} disabled={loading}><Activity size={14} />{loading ? 'Refreshing…' : 'Refresh'}</button></div>
    {error && <div className="route-error"><AlertTriangle size={14} />{error}</div>}
    {usage && <>
      <div className="token-usage-metrics">
        <div><small>TOTAL TOKENS</small><strong>{number(usage.total_tokens)}</strong></div>
        <div><small>INPUT</small><strong>{number(usage.input_tokens)}</strong></div>
        <div><small>OUTPUT</small><strong>{number(usage.output_tokens)}</strong></div>
        <div><small>MODEL RUNS</small><strong>{number(usage.executions)}</strong></div>
      </div>
      {usage.providers.length > 0 ? <div className="token-usage-providers">{usage.providers.map((item) => <div key={item.provider}><strong>{item.provider}</strong><span>{number(item.total_tokens)} tokens · {number(item.executions)} runs</span></div>)}</div> : <p className="token-usage-empty">No model usage has been recorded for this account yet.</p>}
      <p className="token-usage-note">{usage.note}</p>
    </>}
  </article>
}

function RouteComparisonPanel({ providers, task, inputChars, initialProvider, initialModel, patients, accessToken }: {
  providers: Provider[]; task: string; inputChars: number; initialProvider: string; initialModel: string; patients: Patient[]; accessToken: string
}) {
  const [manualProvider, setManualProvider] = useState(initialProvider)
  const [manualModel, setManualModel] = useState(initialModel)
  const [comparison, setComparison] = useState<RouteComparison | null>(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [patientId, setPatientId] = useState('')
  const [extraction, setExtraction] = useState<ExtractionComparison | null>(null)
  const [extractionError, setExtractionError] = useState('')
  const [extractionBusy, setExtractionBusy] = useState(false)
  const [qaQuestion, setQaQuestion] = useState('')
  const eligibleProviders = providers.filter((item) => item.configured && item.healthy && item.free_policy_eligible && item.models.length > 0)
  const selected = eligibleProviders.find((item) => item.provider === manualProvider)

  useEffect(() => {
    if (!patients.some((item) => String(item.id) === patientId)) setPatientId(String(patients[0]?.id ?? ''))
  }, [patients, patientId])

  useEffect(() => {
    if (initialProvider) setManualProvider(initialProvider)
    if (initialModel) setManualModel(initialModel)
  }, [initialProvider, initialModel])

  const compare = async () => {
    setBusy(true); setError(''); setComparison(null)
    try {
      const response = await fetch(`${API}/ai/route-compare`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ task, manual_provider: manualProvider || null, manual_model: manualModel || null, input_chars: inputChars }),
      })
      const data = await response.json()
      if (!response.ok) throw new Error(data.detail || 'Could not compare routes.')
      setComparison(data as RouteComparison)
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Could not compare routes.')
    } finally { setBusy(false) }
  }

  const compareExtraction = async () => {
    setExtractionBusy(true); setExtractionError(''); setExtraction(null)
    try {
      const response = await fetch(`${API}/ai/clinical-extraction-compare`, {
        method: 'POST', headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${accessToken}` },
        body: JSON.stringify({ patient_id: Number(patientId), manual_provider: manualProvider, manual_model: manualModel, task, question: task === 'document_qa' ? qaQuestion : null }),
      })
      const data = await response.json()
      if (!response.ok) throw new Error(data.detail || 'Could not run the extraction comparison.')
      setExtraction(data as ExtractionComparison)
    } catch (reason) {
      setExtractionError(reason instanceof Error ? reason.message : 'Could not run the extraction comparison.')
    } finally {
      setExtractionBusy(false)
      window.dispatchEvent(new Event('medguard-ai-usage-updated'))
    }
  }

  const renderExtractionRun = (label: 'manual' | 'automatic', run: ExtractionRun) => <div className="route-comparison-option extraction-run" key={label}>
    <span className="section-kicker">{label.toUpperCase()} RESULT</span>
    <strong>{run.provider} / {run.model}</strong>
    <p>{run.execution_status === 'success' ? (task === 'document_qa' ? `${run.output?.no_answer ? 'No answer found in the sources' : 'Answer returned'}; ${run.source_matched_facts} answer claim(s) matched cited source text.` : `${run.fact_count} extracted document fact(s); ${run.source_matched_facts} matched cited source text; ${run.unmatched_facts} unmatched.`) : run.error || 'Route unavailable.'}</p>
    <small>{run.execution_status} · {run.latency_ms ?? '—'} ms · {run.input_tokens ?? '—'} in / {run.output_tokens ?? '—'} out · {run.estimated_cost}{run.fallback_used ? ' · fallback used' : ''}</small>
    {run.output && <pre className="extraction-output">{JSON.stringify(run.output, null, 2)}</pre>}
  </div>

  return <article className="surface-card dedicated-card route-comparison-card">
    <div className="section-heading"><div><div className="section-kicker">ROUTE COMPARISON</div><h3>Which mode fits this task?</h3><p>Preview only checks route eligibility. Clinical extraction and document Q&amp;A below run both choices on identical patient sources.</p></div><BrainCircuit size={20} color="#4387c9" /></div>
    <div className="manual-fields route-compare-fields"><label className="field-label" htmlFor="compare-provider">MANUAL PROVIDER</label><div className="select-wrap"><select id="compare-provider" value={manualProvider} onChange={(event) => { setManualProvider(event.target.value); setManualModel(''); setComparison(null) }}><option value="">Select an eligible provider</option>{eligibleProviders.map((item) => <option key={item.provider} value={item.provider}>{item.label}</option>)}</select><ChevronDown size={15} /></div><label className="field-label" htmlFor="compare-model">MANUAL MODEL</label><div className="select-wrap"><select id="compare-model" value={manualModel} disabled={!selected} onChange={(event) => { setManualModel(event.target.value); setComparison(null) }}><option value="">Select a model</option>{(selected?.models ?? []).map((item) => <option key={item} value={item}>{item}</option>)}</select><ChevronDown size={15} /></div></div>
    <button className="button button-dark route-submit" onClick={() => void compare()} disabled={busy || !manualProvider || !manualModel}>{busy ? 'Comparing routes…' : 'Preview manual vs automatic routes'}<ArrowRight size={15} /></button>
    {error && <div className="route-error"><AlertTriangle size={15} />{error}</div>}
    {comparison && <><div className="route-comparison-grid">{(['manual', 'automatic'] as const).map((name) => { const route = comparison.routes[name]; return <div className="route-comparison-option" key={name}><span className="section-kicker">{name.toUpperCase()}</span><strong>{route.available ? `${route.provider} / ${route.model}` : 'Unavailable'}</strong><p>{route.reason}</p>{route.estimated_cost && <small>{route.estimated_cost}</small>}</div> })}</div><div className="route-comparison-recommendation"><strong>Recommendation: {comparison.recommendation === 'none' ? 'No eligible route' : comparison.recommendation}</strong><p>{comparison.recommendation_reason}</p><small>{comparison.comparison_basis} {comparison.message}</small></div></>}
    {(task === 'clinical_extraction' || task === 'document_qa') && <div className="extraction-compare">
      <div className="section-heading"><div><div className="section-kicker">LIVE {task === 'document_qa' ? 'QUESTION ANSWERING' : 'EXTRACTION'} COMPARISON</div><h3>{task === 'document_qa' ? 'Ask both routes about patient sources' : 'Run both routes on patient sources'}</h3><p>Uses the selected patient profile and all processed document pages. Both models receive identical input.</p></div></div>
      <div className="extraction-compare-controls"><label className="field-label" htmlFor="extraction-patient">SYNTHETIC PATIENT RECORD</label><div className="select-wrap"><select id="extraction-patient" value={patientId} onChange={(event) => { setPatientId(event.target.value); setExtraction(null) }}><option value="">Select patient</option>{patients.map((patient) => <option key={patient.id} value={patient.id}>{patient.display_name} · {patient.patient_code}</option>)}</select><ChevronDown size={15} /></div></div>
      {task === 'document_qa' && <div className="extraction-compare-controls"><label className="field-label" htmlFor="document-qa-question">QUESTION FOR BOTH ROUTES</label><textarea id="document-qa-question" className="qa-compare-question" value={qaQuestion} onChange={(event) => { setQaQuestion(event.target.value); setExtraction(null) }} placeholder="e.g. What symptoms and test observations are documented?" /></div>}
      <button className="button button-dark route-submit" onClick={() => void compareExtraction()} disabled={extractionBusy || !patientId || !manualProvider || !manualModel || !accessToken || (task === 'document_qa' && !qaQuestion.trim())}>{extractionBusy ? 'Running both models…' : task === 'document_qa' ? 'Run manual vs automatic Q&A' : 'Run manual vs automatic extraction'}<ArrowRight size={15} /></button>
      <p className="workflow-help">This sends the patient record and processed source text to the selected providers. Use synthetic data only; provider quotas may apply. This is not clinical validation.</p>
      {extractionError && <div className="route-error"><AlertTriangle size={15} />{extractionError}</div>}
      {extraction && <><div className="route-result extraction-source-result"><div className="result-head"><CheckCircle2 size={16} /><strong>Source input loaded</strong></div><p>{extraction.sources.document_count} document(s), {extraction.sources.page_count} processed page(s): {extraction.sources.documents.join(', ')}</p><small>Same input sent to both routes · {extraction.same_input_used ? 'confirmed' : 'not confirmed'}</small><details><summary>Patient record and admission data supplied</summary><pre className="extraction-output">{JSON.stringify(extraction.patient_record, null, 2)}</pre></details></div>
        {extraction.question && <p className="workflow-help"><strong>Question:</strong> {extraction.question}</p>}
        <div className="route-comparison-grid extraction-results">{renderExtractionRun('manual', extraction.manual)}{renderExtractionRun('automatic', extraction.automatic)}</div>
        <div className="route-comparison-recommendation"><strong>Best for this run: {extraction.recommendation}</strong><p>{extraction.recommendation_reason}</p><small>{extraction.comparison_basis} Recommendation is a source-match/format/latency heuristic, not a clinical quality score.</small></div></>}
    </div>}
  </article>
}

function initials(name: string) {
  return name.trim().split(/\s+/).slice(0, 2).map((part) => part[0]?.toUpperCase() ?? '').join('') || 'PT'
}

function shortDate(value: string | null) {
  if (!value) return 'Not recorded'
  return new Intl.DateTimeFormat('en', { day: 'numeric', month: 'short', year: 'numeric' }).format(new Date(`${value}T00:00:00`))
}

export default function App() {
  const [accessToken, setAccessToken] = useState(() => sessionStorage.getItem('medguard_access_token') ?? '')
  const [currentUser, setCurrentUser] = useState<AuthUser | null>(null)
  const [authMode, setAuthMode] = useState<'login' | 'register'>('login')
  const [authEmail, setAuthEmail] = useState('')
  const [authName, setAuthName] = useState('')
  const [authPassword, setAuthPassword] = useState('')
  const [authError, setAuthError] = useState('')
  const [authLoading, setAuthLoading] = useState(false)
  const [activeNav, setActiveNav] = useState('Overview')
  const [mobileNavOpen, setMobileNavOpen] = useState(false)
  const [backend, setBackend] = useState<'checking' | 'connected' | 'unavailable'>('checking')
  const [database, setDatabase] = useState('Checking…')
  const [providers, setProviders] = useState<Provider[]>([])
  const [patients, setPatients] = useState<Patient[]>([])
  const [patientsLoading, setPatientsLoading] = useState(true)
  const [patientLoadError, setPatientLoadError] = useState('')
  const [admissions, setAdmissions] = useState<Admission[]>([])
  const [documents, setDocuments] = useState<ClinicalDocument[]>([])
  const [documentsLoading, setDocumentsLoading] = useState(false)
  const [documentsError, setDocumentsError] = useState('')
  const [documentFile, setDocumentFile] = useState<File | null>(null)
  const [documentPatientId, setDocumentPatientId] = useState('')
  const [documentAdmissionId, setDocumentAdmissionId] = useState('')
  const [documentUploading, setDocumentUploading] = useState(false)
  const [documentUploadError, setDocumentUploadError] = useState('')
  const [expandedDocument, setExpandedDocument] = useState<number | null>(null)
  const [evidencePatientId, setEvidencePatientId] = useState('')
  const [evidenceAdmissionId, setEvidenceAdmissionId] = useState('')
  const [evidenceQuestion, setEvidenceQuestion] = useState('')
  const [evidenceAnswerMode, setEvidenceAnswerMode] = useState<'evidence_only' | 'model_assisted'>('evidence_only')
  const [evidenceResult, setEvidenceResult] = useState<EvidenceResult | null>(null)
  const [evidenceLoading, setEvidenceLoading] = useState(false)
  const [evidenceError, setEvidenceError] = useState('')
  const [admissionsLoading, setAdmissionsLoading] = useState(false)
  const [admissionModal, setAdmissionModal] = useState(false)
  const [admissionDraft, setAdmissionDraft] = useState<AdmissionDraft>(emptyAdmission)
  const [admissionSaving, setAdmissionSaving] = useState(false)
  const [admissionError, setAdmissionError] = useState('')
  const [mode, setMode] = useState<'manual' | 'automatic'>('automatic')
  const [task, setTask] = useState('clinical_extraction')
  const [provider, setProvider] = useState('')
  const [model, setModel] = useState('')
  const [routeResult, setRouteResult] = useState<RouteResult | null>(null)
  const [routeError, setRouteError] = useState('')
  const [routeLoading, setRouteLoading] = useState(false)
  const [searchText, setSearchText] = useState('')
  const [patientModal, setPatientModal] = useState(false)
  const [patientDraft, setPatientDraft] = useState<PatientDraft>(emptyDraft)
  const [patientSaving, setPatientSaving] = useState(false)
  const [patientError, setPatientError] = useState('')
  const [notice, setNotice] = useState('')
  const [summaries, setSummaries] = useState<DischargeSummary[]>([])
  const [summaryPatientId, setSummaryPatientId] = useState('')
  const [summaryMode, setSummaryMode] = useState<'evidence_only' | 'model'>('evidence_only')
  const [selectedSummaryId, setSelectedSummaryId] = useState<number | null>(null)
  const [summaryReviewNote, setSummaryReviewNote] = useState('Reviewed against available source pages.')
  const [verifierProvider, setVerifierProvider] = useState('')
  const [verifierModel, setVerifierModel] = useState('')
  const [summaryBusy, setSummaryBusy] = useState(false)
  const [verificationError, setVerificationError] = useState('')
  const [workflowError, setWorkflowError] = useState('')
  const [evaluationCases, setEvaluationCases] = useState<EvaluationCase[]>([])
  const [evaluationBusy, setEvaluationBusy] = useState(false)
  const [xrayFile, setXrayFile] = useState<File | null>(null)
  const [xrayResult, setXrayResult] = useState<VisionResult | null>(null)
  const [xrayBusy, setXrayBusy] = useState(false)
  const [xrayStatus, setXrayStatus] = useState('Research checkpoint status has not been checked.')
  const [auditEvents, setAuditEvents] = useState<Array<{id:number;action:string;resource_type:string;resource_id:string|null;created_at:string;details:Record<string,unknown>|null}>>([])
  const [auditError, setAuditError] = useState('')
  const [aiPrompt, setAiPrompt] = useState('Extract only the facts explicitly stated in the synthetic source text. Return JSON and preserve unknowns.\n\nSource: ')
  const [aiResponse, setAiResponse] = useState('')
  const [aiBusy, setAiBusy] = useState(false)
  const [benchmarkResults, setBenchmarkResults] = useState<Array<{provider:string;model:string;status:'PASS'|'FAIL';latency_ms:number|null;input_tokens?:number|null;output_tokens?:number|null;estimated_cost:string;fallback_used?:boolean}>>([])
  const [benchmarkBusy, setBenchmarkBusy] = useState(false)

  const loadPatients = useCallback(async (token = accessToken) => {
    if (!token) { setPatients([]); setPatientsLoading(false); return }
    setPatientsLoading(true)
    try {
      const response = await fetch(`${API}/patients`, { headers: { Authorization: `Bearer ${token}` } })
      if (!response.ok) throw new Error(`Patient request failed (${response.status})`)
      const data = await response.json() as Patient[]
      setPatients(data)
      setPatientLoadError('')
    } catch (error) {
      setPatientLoadError(error instanceof Error ? error.message : 'Could not load patient records.')
    } finally {
      setPatientsLoading(false)
    }
  }, [accessToken])

  const loadAdmissions = useCallback(async (token = accessToken) => {
    if (!token) { setAdmissions([]); return }
    setAdmissionsLoading(true)
    try {
      const response = await fetch(`${API}/admissions?limit=8`, { headers: { Authorization: `Bearer ${token}` } })
      if (!response.ok) throw new Error(`Admission request failed (${response.status})`)
      setAdmissions(await response.json() as Admission[])
    } catch {
      setAdmissions([])
    } finally {
      setAdmissionsLoading(false)
    }
  }, [accessToken])

  const loadDocuments = useCallback(async (token = accessToken) => {
    if (!token) { setDocuments([]); return }
    setDocumentsLoading(true)
    try {
      const response = await fetch(`${API}/documents?limit=100`, { headers: { Authorization: `Bearer ${token}` } })
      if (!response.ok) throw new Error(`Document request failed (${response.status})`)
      setDocuments(await response.json() as ClinicalDocument[])
      setDocumentsError('')
    } catch (error) {
      setDocumentsError(error instanceof Error ? error.message : 'Could not load documents.')
    } finally { setDocumentsLoading(false) }
  }, [accessToken])

  const loadSummaries = useCallback(async (token = accessToken) => {
    if (!token) { setSummaries([]); return }
    try {
      const response = await fetch(`${API}/summaries`, { headers: { Authorization: `Bearer ${token}` } })
      if (!response.ok) throw new Error(`Summary request failed (${response.status})`)
      setSummaries(await response.json() as DischargeSummary[])
    } catch (error) { setWorkflowError(error instanceof Error ? error.message : 'Could not load summaries.') }
  }, [accessToken])

  useEffect(() => {
    let cancelled = false
    const loadWorkspace = async () => {
      try {
        const response = await fetch(`${API}/health`)
        if (!response.ok) throw new Error('API unavailable')
        const health = await response.json()
        if (!cancelled) {
          setBackend('connected')
          setDatabase(health.database ?? 'Status not reported')
        }
      } catch {
        if (!cancelled) {
          setBackend('unavailable')
          setDatabase('Unavailable')
        }
      }
      try {
        const response = await fetch(`${API}/ai/providers`)
        if (!response.ok) throw new Error('Provider request failed')
        const data = await response.json() as ProviderResponse
        if (!cancelled) {
          setProviders(data.providers)
          const first = data.providers.find((item) => item.configured && item.healthy && item.free_policy_eligible && item.models.length > 0)
          if (first) {
            setProvider(first.provider)
            setModel(first.models[0])
          }
        }
      } catch {
        if (!cancelled) setRouteError('Could not load provider availability. Check the API connection.')
      }
    }
    void loadWorkspace()
    return () => { cancelled = true }
  }, [])

  useEffect(() => {
    if (!accessToken) {
      setCurrentUser(null)
      setPatients([])
      setAdmissions([])
      setDocuments([])
      setPatientsLoading(false)
      return
    }
    let cancelled = false
    const restoreSession = async () => {
      try {
        const response = await fetch(`${API}/auth/me`, { headers: { Authorization: `Bearer ${accessToken}` } })
        if (!response.ok) throw new Error('Your session expired. Please sign in again.')
        const user = await response.json() as AuthUser
        if (!cancelled) { setCurrentUser(user); void loadPatients(accessToken); void loadAdmissions(accessToken); void loadDocuments(accessToken); void loadSummaries(accessToken) }
      } catch (error) {
        if (!cancelled) {
          sessionStorage.removeItem('medguard_access_token')
          setAccessToken('')
          setCurrentUser(null)
          if (error instanceof Error && error.message !== 'Failed to fetch') setAuthError(error.message)
        }
      }
    }
    void restoreSession()
    return () => { cancelled = true }
  }, [accessToken, loadAdmissions, loadDocuments, loadPatients, loadSummaries])

  const submitAuth = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    setAuthLoading(true)
    setAuthError('')
    try {
      if (authMode === 'register') {
        const registration = await fetch(`${API}/auth/register`, {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ email: authEmail, display_name: authName, password: authPassword }),
        })
        const registered = await registration.json()
        if (!registration.ok) throw new Error(registered.detail || 'Could not create account.')
      }
      const response = await fetch(`${API}/auth/login`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ email: authEmail, password: authPassword }),
      })
      const data = await response.json() as AuthToken & { detail?: string }
      if (!response.ok) throw new Error(data.detail || 'Sign-in failed.')
      sessionStorage.setItem('medguard_access_token', data.access_token)
      setCurrentUser(data.user)
      setAccessToken(data.access_token)
      setAuthPassword('')
    } catch (error) {
      setAuthError(error instanceof Error ? error.message : 'Could not sign in.')
    } finally {
      setAuthLoading(false)
    }
  }

  const signOut = async () => {
    try { await fetch(`${API}/auth/logout`, { method: 'POST', headers: { Authorization: `Bearer ${accessToken}` } }) } catch { /* Clear the local session even if the API is offline. */ }
    finally {
      sessionStorage.removeItem('medguard_access_token')
      setAccessToken('')
      setCurrentUser(null)
      setPatients([])
    }
  }

  const selectedProvider = providers.find((item) => item.provider === provider)
  const selectedSummary = summaries.find((item) => item.id === selectedSummaryId) ?? null
  useEffect(() => {
    setSummaryReviewNote(selectedSummary?.review_note || 'Reviewed against available source pages.')
  }, [selectedSummaryId, selectedSummary?.review_note])
  const updateSummaryText = (section: string, index: number, text: string) => {
    if (!selectedSummary) return
    const rows = [...(selectedSummary.content[section] as SummaryStatement[])]
    rows[index] = { ...rows[index], text }
    const updated = { ...selectedSummary, content: { ...selectedSummary.content, [section]: rows } }
    setSummaries((current) => current.map((item) => item.id === updated.id ? updated : item))
  }
  const filteredPatients = useMemo(() => {
    const query = searchText.trim().toLowerCase()
    if (!query) return patients
    return patients.filter((patient) => `${patient.display_name} ${patient.patient_code}`.toLowerCase().includes(query))
  }, [patients, searchText])

  const runRoutePreview = async () => {
    setRouteLoading(true)
    setRouteError('')
    setRouteResult(null)
    try {
      const response = await fetch(`${API}/ai/route-preview`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          mode,
          task,
          selected_provider: mode === 'manual' ? provider : null,
          selected_model: mode === 'manual' ? model : null,
          input_chars: aiPrompt.length,
        }),
      })
      const data = await response.json()
      if (!response.ok) throw new Error(data.detail || 'Routing preview failed')
      setRouteResult(data as RouteResult)
    } catch (error) {
      setRouteError(error instanceof Error ? error.message : 'Could not preview the model route.')
    } finally {
      setRouteLoading(false)
    }
  }

  const executeModel = async () => {
    setAiBusy(true); setWorkflowError(''); setAiResponse('')
    try {
      const response = await fetch(`${API}/ai/execute`, { method: 'POST', headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${accessToken}` },
        body: JSON.stringify({ task, prompt: aiPrompt, mode, provider: mode === 'manual' ? provider : null, model: mode === 'manual' ? model : null }) })
      const data = await response.json()
      if (!response.ok) throw new Error(data.detail || 'Model execution failed.')
      setAiResponse(`${data.task} · ${data.provider} / ${data.model} · ${data.execution_status} · ${data.latency_ms} ms · ${data.input_tokens ?? '—'} in / ${data.output_tokens ?? '—'} out · ${data.estimated_cost}${data.fallback_used ? ' · fallback used' : ''}\n${data.routing_reason}\n\n${data.text}`)
      window.dispatchEvent(new Event('medguard-ai-usage-updated'))
    } catch (error) { setWorkflowError(error instanceof Error ? error.message : 'Model execution failed.') }
    finally { setAiBusy(false) }
  }

  const generateSummary = async () => {
    if (!summaryPatientId) return
    setSummaryBusy(true); setWorkflowError('')
    try {
      const response = await fetch(`${API}/summaries/generate`, { method: 'POST', headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${accessToken}` },
        body: JSON.stringify({ patient_id: Number(summaryPatientId), mode: summaryMode, routing_mode: mode, provider: mode === 'manual' ? provider : null, model: mode === 'manual' ? model : null }) })
      const data = await response.json()
      if (!response.ok) throw new Error(data.detail || 'Could not generate summary.')
      const summary = data as DischargeSummary
      setSummaries((current) => [summary, ...current.filter((item) => item.id !== summary.id)])
      setSelectedSummaryId(summary.id)
      setNotice(summaryMode === 'evidence_only' ? 'Evidence-only draft created.' : 'Model draft created and source-checked.')
    } catch (error) { setWorkflowError(error instanceof Error ? error.message : 'Could not generate summary.') }
    finally { setSummaryBusy(false) }
  }

  const saveSummaryEdits = async () => {
    if (!selectedSummaryId || !selectedSummary) return
    setSummaryBusy(true); setWorkflowError('')
    try {
      const content = selectedSummary.content
      const response = await fetch(`${API}/summaries/${selectedSummaryId}`, { method: 'PATCH', headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${accessToken}` }, body: JSON.stringify({ content }) })
      const data = await response.json()
      if (!response.ok) throw new Error(data.detail || 'Could not save the draft.')
      const summary = data as DischargeSummary
      setSummaries((current) => current.map((item) => item.id === summary.id ? summary : item))
      setNotice(`Draft saved as version ${summary.version}.`)
    } catch (error) { setWorkflowError(error instanceof Error ? error.message : 'Could not save the draft.') }
    finally { setSummaryBusy(false) }
  }

  const reviewSummary = async (action: 'approve' | 'reject' | 'request_revision') => {
    if (!selectedSummaryId) return
    setSummaryBusy(true); setWorkflowError('')
    try {
      const response = await fetch(`${API}/summaries/${selectedSummaryId}/review`, { method: 'POST', headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${accessToken}` }, body: JSON.stringify({ action, note: summaryReviewNote }) })
      const data = await response.json()
      if (!response.ok) throw new Error(data.detail || 'Review action failed.')
      const summary = data as DischargeSummary
      setSummaries((current) => current.map((item) => item.id === summary.id ? summary : item))
      setNotice(`Summary ${summary.status.replace('_', ' ')}.`)
    } catch (error) { setWorkflowError(error instanceof Error ? error.message : 'Review action failed.') }
    finally { setSummaryBusy(false) }
  }

  const verifySummary = async () => {
    if (!selectedSummaryId || (mode === 'manual' && (!verifierProvider || !verifierModel))) return
    setSummaryBusy(true); setWorkflowError(''); setVerificationError('')
    try {
      const response = await fetch(`${API}/summaries/${selectedSummaryId}/verify`, { method: 'POST', headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${accessToken}` }, body: JSON.stringify({ routing_mode: mode, provider: mode === 'manual' ? verifierProvider : null, model: mode === 'manual' ? verifierModel : null }) })
      const data = await response.json()
      if (!response.ok) throw new Error(data.detail || 'Independent verification failed.')
      const summary = data as DischargeSummary
      setSummaries((current) => current.map((item) => item.id === summary.id ? summary : item))
      setNotice('Independent model comparison saved; clinician review is still required.')
    } catch (error) { setVerificationError(error instanceof Error ? error.message : 'Independent verification failed.') }
    finally { setSummaryBusy(false) }
  }

  const runEvaluations = async () => {
    setEvaluationBusy(true); setWorkflowError('')
    try {
      const response = await fetch(`${API}/evaluations/run`, { method: 'POST', headers: { Authorization: `Bearer ${accessToken}` } })
      const data = await response.json()
      if (!response.ok) throw new Error(data.detail || 'Evaluation run failed.')
      setEvaluationCases(data.cases as EvaluationCase[])
    } catch (error) { setWorkflowError(error instanceof Error ? error.message : 'Evaluation run failed.') }
    finally { setEvaluationBusy(false) }
  }

  const runModelBenchmark = async () => {
    setBenchmarkBusy(true); setWorkflowError(''); setBenchmarkResults([])
    try {
      const response = await fetch(`${API}/ai/benchmark`, { method: 'POST', headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${accessToken}` }, body: JSON.stringify({ task: task === 'image_analysis' ? 'clinical_extraction' : task }) })
      const data = await response.json()
      if (!response.ok) throw new Error(data.detail || 'No eligible providers completed the synthetic benchmark.')
      setBenchmarkResults(data.results as typeof benchmarkResults)
      window.dispatchEvent(new Event('medguard-ai-usage-updated'))
    } catch (error) { setWorkflowError(error instanceof Error ? error.message : 'Synthetic provider benchmark failed.') }
    finally { setBenchmarkBusy(false) }
  }

  const runXray = async () => {
    if (!xrayFile) return
    setXrayBusy(true); setWorkflowError(''); setXrayResult(null)
    try {
      const body = new FormData(); body.append('file', xrayFile)
      const response = await fetch(`${API}/vision/predict`, { method: 'POST', headers: { Authorization: `Bearer ${accessToken}` }, body })
      const data = await response.json()
      if (!response.ok) throw new Error(data.detail || 'Research inference unavailable.')
      setXrayResult(data as VisionResult)
    } catch (error) { setWorkflowError(error instanceof Error ? error.message : 'Research inference unavailable.') }
    finally { setXrayBusy(false) }
  }

  const loadAudit = async () => {
    setAuditError('')
    try {
      const response = await fetch(`${API}/audit?limit=100`, { headers: { Authorization: `Bearer ${accessToken}` } })
      const data = await response.json()
      if (!response.ok) throw new Error(data.detail || 'Audit dashboard is available to administrators only.')
      setAuditEvents(data)
    } catch (error) { setAuditError(error instanceof Error ? error.message : 'Could not load audit events.') }
  }

  const createPatient = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    setPatientSaving(true)
    setPatientError('')
    try {
      const response = await fetch(`${API}/patients`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${accessToken}` },
        body: JSON.stringify({
          patient_code: patientDraft.patient_code.trim(),
          display_name: patientDraft.display_name.trim(),
          date_of_birth: patientDraft.date_of_birth || null,
          notes: patientDraft.notes.trim() || null,
        }),
      })
      const data = await response.json()
      if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : 'Could not create patient.')
      setPatients((current) => [data as Patient, ...current])
      setPatientDraft(emptyDraft)
      setPatientModal(false)
      setNotice('Synthetic patient record created.')
      window.setTimeout(() => setNotice(''), 4000)
    } catch (error) {
      setPatientError(error instanceof Error ? error.message : 'Could not create patient.')
    } finally {
      setPatientSaving(false)
    }
  }

  const createAdmission = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    setAdmissionSaving(true)
    setAdmissionError('')
    try {
      const response = await fetch(`${API}/admissions`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${accessToken}` },
        body: JSON.stringify({
          patient_id: Number(admissionDraft.patient_id),
          admission_reference: admissionDraft.admission_reference.trim(),
          department: admissionDraft.department.trim() || null,
          admission_date: admissionDraft.admission_date || null,
        }),
      })
      const data = await response.json()
      if (!response.ok) throw new Error(data.detail || 'Could not create admission.')
      setAdmissions((current) => [data as Admission, ...current].slice(0, 8))
      setAdmissionDraft(emptyAdmission)
      setAdmissionModal(false)
      setNotice('Admission record created.')
    } catch (error) {
      setAdmissionError(error instanceof Error ? error.message : 'Could not create admission.')
    } finally {
      setAdmissionSaving(false)
    }
  }

  const uploadDocument = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    if (!documentFile || !documentPatientId) return
    setDocumentUploading(true)
    setDocumentUploadError('')
    const body = new FormData()
    body.append('file', documentFile)
    body.append('patient_id', documentPatientId)
    if (documentAdmissionId) body.append('admission_id', documentAdmissionId)
    try {
      const response = await fetch(`${API}/documents`, { method: 'POST', headers: { Authorization: `Bearer ${accessToken}` }, body })
      const data = await response.json()
      if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : 'Could not process this document.')
      const result = data as ClinicalDocument
      setDocuments((current) => [result, ...current])
      setDocumentFile(null)
      setDocumentAdmissionId('')
      setNotice(result.status === 'processed' ? 'Document stored and text extracted with page references.' : 'Document stored. OCR setup is needed to extract its text.')
    } catch (error) {
      setDocumentUploadError(error instanceof Error ? error.message : 'Could not upload document.')
    } finally { setDocumentUploading(false) }
  }

  const openDocumentEvidence = async (documentId: number) => {
    if (expandedDocument === documentId) { setExpandedDocument(null); return }
    try {
      const response = await fetch(`${API}/documents/${documentId}`, { headers: { Authorization: `Bearer ${accessToken}` } })
      const data = await response.json()
      if (!response.ok) throw new Error(data.detail || 'Could not load extracted pages.')
      const detail = data as ClinicalDocument
      setDocuments((current) => current.map((document) => document.id === detail.id ? detail : document))
      setExpandedDocument(documentId)
    } catch (error) {
      setDocumentsError(error instanceof Error ? error.message : 'Could not load extracted pages.')
    }
  }

  const searchEvidence = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    if (!evidencePatientId) return
    setEvidenceLoading(true)
    setEvidenceError('')
    setEvidenceResult(null)
    try {
      const response = await fetch(`${API}/rag/query`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${accessToken}` },
        body: JSON.stringify({ patient_id: Number(evidencePatientId), admission_id: evidenceAdmissionId ? Number(evidenceAdmissionId) : null, question: evidenceQuestion.trim(), top_k: 5, answer_mode: evidenceAnswerMode, routing_mode: mode, provider: mode === 'manual' ? provider : null, model: mode === 'manual' ? model : null }),
      })
      const data = await response.json()
      if (!response.ok) throw new Error(data.detail || 'Evidence search failed.')
      setEvidenceResult(data as EvidenceResult)
    } catch (error) {
      setEvidenceError(error instanceof Error ? error.message : 'Could not search the selected patient records.')
    } finally { setEvidenceLoading(false) }
  }

  const openCitation = (citation: EvidenceCitation) => {
    setActiveNav('Documents')
    setMobileNavOpen(false)
    window.scrollTo({ top: 0, behavior: 'smooth' })
    void openDocumentEvidence(citation.document_id)
  }

  const readyCount = providers.filter((item) => item.configured && item.healthy && item.free_policy_eligible && item.models.length > 0).length
  const selectNavigation = (label: string) => {
    setActiveNav(label)
    setMobileNavOpen(false)
    window.scrollTo({ top: 0, behavior: 'smooth' })
  }

  const renderSection = () => {
    if (!currentUser) return null
    if (activeNav === 'Patients') return <>
      <div className="section-hero patients-hero"><div><span className="section-kicker">PATIENT DIRECTORY</span><h2>Patient records</h2><p>Search and review synthetic patient profiles stored in your local database.</p></div><button className="button button-primary" onClick={() => { setPatientModal(true); setPatientError('') }}><Plus size={16} /> Add patient</button></div>
      <div className="section-stat-row"><div className="section-stat"><span className="metric-icon blue"><Users size={18} /></span><span><small>Total records</small><strong>{patients.length}</strong></span></div><div className="section-stat"><span className="metric-icon teal"><ClipboardList size={18} /></span><span><small>Linked admissions</small><strong>{admissions.length}</strong></span></div><div className="section-stat"><span className="metric-icon violet"><ShieldCheck size={18} /></span><span><small>Data mode</small><strong>Synthetic</strong></span></div></div>
      <article className="surface-card dedicated-card"><div className="section-heading"><div><div className="section-kicker">RECORD INDEX</div><h3>All patient records</h3><p>Clinician and radiologist access follows administrator-managed patient assignments.</p></div><label className="directory-search"><Search size={15} /><input aria-label="Filter patient records" placeholder="Filter by name or record ID" value={searchText} onChange={(event) => setSearchText(event.target.value)} /></label></div>
        {patientLoadError ? <div className="inline-error"><AlertTriangle size={17} /><span>{patientLoadError}</span><button onClick={() => void loadPatients()}>Retry</button></div> : patientsLoading ? <div className="empty-state loading-state"><span className="loading-spinner" /><strong>Loading patient records…</strong></div> : patients.length === 0 ? <div className="empty-state"><div className="empty-icon"><Users size={22} /></div><strong>No patient records yet</strong><span>Create a fictional record to begin.</span><button className="button button-primary small" onClick={() => setPatientModal(true)}><Plus size={15} /> Create first record</button></div> : filteredPatients.length === 0 ? <div className="empty-state"><div className="empty-icon"><Search size={22} /></div><strong>No matching records</strong><span>Try another name or record ID.</span></div> : <div className="patient-table-wrap"><table className="patient-table"><thead><tr><th>PATIENT</th><th>RECORD ID</th><th>DATE OF BIRTH</th><th>ADMISSIONS</th></tr></thead><tbody>{filteredPatients.map((patient) => <tr key={patient.id}><td><div className="patient-name"><span className="avatar patient-avatar">{initials(patient.display_name)}</span><span><strong>{patient.display_name}</strong><small>Local patient record</small></span></div></td><td><span className="record-code">{patient.patient_code}</span></td><td>{shortDate(patient.date_of_birth)}</td><td><span className="not-linked">{admissions.filter((a) => a.patient_id === patient.id).length}</span></td></tr>)}</tbody></table></div>}
      </article>
      <div className="privacy-note"><ShieldCheck size={17} /><span><strong>Privacy reminder</strong> This prototype is for synthetic data only. Do not enter identifiable patient information.</span></div>
    </>

    if (activeNav === 'Admissions') return <>
      <div className="section-hero admissions-hero"><div><span className="section-kicker">CARE EPISODES</span><h2>Admissions</h2><p>Track synthetic care episodes and their relationship to a patient record.</p></div><button className="button button-primary" onClick={() => { setAdmissionDraft({ ...emptyAdmission, patient_id: patients[0] ? String(patients[0].id) : '' }); setAdmissionModal(true); setAdmissionError('') }} disabled={!patients.length || currentUser.role === 'radiologist'}><Plus size={16} /> Add admission</button></div>
      <div className="section-stat-row"><div className="section-stat"><span className="metric-icon teal"><Activity size={18} /></span><span><small>Open</small><strong>{admissions.filter((a) => a.status === 'open').length}</strong></span></div><div className="section-stat"><span className="metric-icon blue"><CheckCircle2 size={18} /></span><span><small>Discharged</small><strong>{admissions.filter((a) => a.status === 'discharged').length}</strong></span></div><div className="section-stat"><span className="metric-icon amber"><ClipboardList size={18} /></span><span><small>Total episodes</small><strong>{admissions.length}</strong></span></div></div>
      <article className="surface-card dedicated-card"><div className="section-heading"><div><div className="section-kicker">ADMISSION REGISTER</div><h3>Recent care episodes</h3><p>Records are linked to an existing synthetic patient.</p></div><span className="status-pill"><span className="status-dot green" /> API SYNC</span></div>{admissionsLoading ? <div className="empty-state loading-state"><span className="loading-spinner" /><strong>Loading admissions…</strong></div> : admissions.length === 0 ? <div className="empty-state"><div className="empty-icon"><ClipboardList size={22} /></div><strong>No admissions recorded</strong><span>Add a patient first, then create a linked admission.</span></div> : <div className="patient-table-wrap"><table className="patient-table"><thead><tr><th>REFERENCE</th><th>PATIENT</th><th>DEPARTMENT</th><th>ADMISSION DATE</th><th>STATUS</th></tr></thead><tbody>{admissions.map((admission) => <tr key={admission.id}><td><span className="record-code">{admission.admission_reference}</span></td><td>{patients.find((p) => p.id === admission.patient_id)?.display_name ?? `Patient #${admission.patient_id}`}</td><td>{admission.department ?? 'Not specified'}</td><td>{shortDate(admission.admission_date)}</td><td><span className={`admission-status ${admission.status}`}>{admission.status}</span></td></tr>)}</tbody></table></div>}</article>
    </>

    if (activeNav === 'Model routing') return <>
      <div className="section-hero routing-hero"><div><span className="section-kicker">AI CONTROL PLANE</span><h2>Model routing</h2><p>Inspect free-policy eligibility and preview which configured provider could handle a task.</p></div><div className="workflow-controls"><button className="button button-outline" onClick={() => void runModelBenchmark()} disabled={benchmarkBusy || task === 'image_analysis'}>{benchmarkBusy ? 'Benchmarking…' : 'Run synthetic provider benchmark'}</button><span className="status-pill"><span className="status-dot green" /> NO PAID CALLS</span></div></div>
      <TokenUsagePanel accessToken={accessToken} />
      <div className="routing-page-grid"><article className="surface-card dedicated-card"><div className="section-heading"><div><div className="section-kicker">ROUTE CONFIGURATION</div><h3>Preview a route</h3><p>This selects a candidate only; it does not run a model.</p></div><BrainCircuit size={21} color="#4387c9" /></div><div className="mode-toggle" role="group" aria-label="Model selection mode"><button className={mode === 'automatic' ? 'selected' : ''} onClick={() => { setMode('automatic'); setRouteResult(null); setRouteError('') }}><Sparkles size={14} /> Automatic</button><button className={mode === 'manual' ? 'selected' : ''} onClick={() => { setMode('manual'); setRouteResult(null); setRouteError('') }}><Settings2 size={14} /> Manual</button></div><label className="field-label" htmlFor="page-task-select">TASK TYPE</label><div className="select-wrap"><select id="page-task-select" value={task} onChange={(event) => setTask(event.target.value)}><option value="clinical_extraction">Clinical extraction</option><option value="discharge_summary">Discharge summary draft</option><option value="verification">Claim verification</option><option value="image_analysis">Image analysis</option><option value="document_qa">Document question answering</option></select><ChevronDown size={15} /></div>{mode === 'manual' && <div className="manual-fields"><label className="field-label" htmlFor="page-provider-select">PROVIDER</label><div className="select-wrap"><select id="page-provider-select" value={provider} onChange={(event) => { setProvider(event.target.value); setModel('') }}><option value="">Choose provider</option>{providers.map((item) => <option key={item.provider} value={item.provider} disabled={!item.configured || !item.healthy || !item.free_policy_eligible || !item.models.length}>{item.label}</option>)}</select><ChevronDown size={15} /></div><label className="field-label" htmlFor="page-model-select">MODEL</label><div className="select-wrap"><select id="page-model-select" value={model} onChange={(event) => setModel(event.target.value)} disabled={!selectedProvider?.models.length || !selectedProvider.healthy || !selectedProvider.free_policy_eligible}><option value="">Choose model</option>{(selectedProvider?.models ?? []).map((item) => <option key={item} value={item}>{item}</option>)}</select><ChevronDown size={15} /></div></div>}<button className="button button-dark full route-submit" onClick={() => void runRoutePreview()} disabled={routeLoading || (mode === 'manual' && (!provider || !model || !selectedProvider?.configured || !selectedProvider.healthy || !selectedProvider.free_policy_eligible))}>{routeLoading ? 'Checking…' : 'Preview routing decision'}<ArrowRight size={16} /></button>{routeError && <div className="route-error"><AlertTriangle size={15} />{routeError}</div>}{routeResult && <div className="route-result"><div className="result-head"><CheckCircle2 size={16} /><strong>Route preview</strong></div><div className="result-model">{routeResult.provider}<span>/</span>{routeResult.model}</div><p>{routeResult.reason}</p><small>{routeResult.message} · Estimated cost: {routeResult.estimated_cost}</small>{routeResult.fallbacks && routeResult.fallbacks.length > 0 && <small>Fallbacks: {routeResult.fallbacks.map((item) => `${item.provider}/${item.model}`).join(', ')}</small>}</div>}</article><article className="surface-card dedicated-card provider-card"><div className="section-heading"><div><div className="section-kicker">PROVIDER INVENTORY</div><h3>Available providers</h3><p>Reported by the local API.</p></div><span className="metric-icon blue"><Server size={17} /></span></div>{providers.map((item) => <div className="provider-row" key={item.provider}><span className={`provider-state ${item.configured && item.healthy && item.free_policy_eligible && item.models.length > 0 ? 'on' : ''}`} /><span><strong>{item.label}</strong><small>{item.models.length ? item.models.join(', ') : item.note}</small></span><em>{item.configured && item.healthy && item.free_policy_eligible && item.models.length > 0 ? 'HEALTHY · ELIGIBLE' : item.configured && !item.healthy ? 'UNHEALTHY' : 'UNAVAILABLE'}</em></div>)}</article></div><RouteComparisonPanel providers={providers} task={task} inputChars={aiPrompt.length} initialProvider={provider} initialModel={model} patients={patients} accessToken={accessToken} />{benchmarkResults.length > 0 && <article className="surface-card dedicated-card"><div className="section-heading"><div><div className="section-kicker">SYNTHETIC PROVIDER CHECK</div><h3>Format and latency results</h3><p>Not a model-quality or clinical benchmark.</p></div></div>{benchmarkResults.map((item) => <div className="provider-row" key={`${item.provider}-${item.model}`}><span className={`provider-state ${item.status === 'PASS' ? 'on' : ''}`} /><span><strong>{item.provider} / {item.model}</strong><small>{item.latency_ms ?? '—'} ms · {item.input_tokens ?? '—'} in / {item.output_tokens ?? '—'} out · {item.estimated_cost}{item.fallback_used ? ' · fallback used' : ''}</small></span><em>{item.status}</em></div>)}</article>}
      <article className="surface-card dedicated-card ai-execution-card"><div className="section-heading"><div><div className="section-kicker">MODEL EXECUTION</div><h3>Run a documentation task</h3><p>Only configured providers can run. Keep input synthetic and check provider terms before cloud use.</p></div><span className="metric-icon violet"><BrainCircuit size={17} /></span></div><label className="field-label" htmlFor="ai-prompt">SYNTHETIC PROMPT OR SOURCE EXCERPT</label><textarea id="ai-prompt" className="evidence-question-input" rows={7} maxLength={60000} value={aiPrompt} onChange={(event) => setAiPrompt(event.target.value)} /><button className="button button-dark full" onClick={() => void executeModel()} disabled={aiBusy || !aiPrompt.trim() || task === 'image_analysis'}>{aiBusy ? 'Calling configured model…' : task === 'image_analysis' ? 'Use X-ray research workspace' : 'Execute with selected route'}<ArrowRight size={16} /></button>{workflowError && activeNav === 'Model routing' && <div className="route-error"><AlertTriangle size={15} />{workflowError}</div>}{aiResponse && <pre className="ai-response">{aiResponse}</pre>}<div className="privacy-note"><LockKeyhole size={16} /><span><strong>Explicit route only</strong> Automatic routing never chooses a paid provider. Cloud providers must be configured and permitted in backend settings.</span></div></article>
      <div className="privacy-note"><LockKeyhole size={17} /><span><strong>Cost guard active</strong> Route preview makes no provider call; execution is separately recorded without storing prompt content in audit logs.</span></div>
    </>

    if (activeNav === 'Evidence workspace') return <>
      <div className="section-hero evidence-hero"><div><span className="section-kicker">MILESTONE 4 · RETRIEVAL</span><h2>Evidence workspace</h2><p>Search only the selected patient’s processed source documents and inspect the exact page for each relevant excerpt.</p></div><span className="milestone-badge"><BookOpenCheck size={14} /> Patient-scoped</span></div>
      <div className="evidence-layout"><form className="surface-card evidence-query-card" onSubmit={searchEvidence}><div className="section-heading"><div><div className="section-kicker">ASK THE RECORD</div><h3>Find supporting passages</h3><p>Questions are matched against extracted record text.</p></div><span className="metric-icon violet"><Search size={17} /></span></div><label className="field-label" htmlFor="evidence-patient">PATIENT</label><div className="select-wrap"><select id="evidence-patient" required value={evidencePatientId} onChange={(event) => { setEvidencePatientId(event.target.value); setEvidenceAdmissionId(''); setEvidenceResult(null) }}><option value="">Select a patient</option>{patients.map((patient) => <option key={patient.id} value={patient.id}>{patient.display_name} · {patient.patient_code}</option>)}</select><ChevronDown size={15} /></div><label className="field-label" htmlFor="evidence-admission">CARE EPISODE <span className="optional-label">OPTIONAL</span></label><div className="select-wrap"><select id="evidence-admission" value={evidenceAdmissionId} onChange={(event) => { setEvidenceAdmissionId(event.target.value); setEvidenceResult(null) }} disabled={!evidencePatientId}><option value="">Search all admissions</option>{admissions.filter((admission) => String(admission.patient_id) === evidencePatientId).map((admission) => <option key={admission.id} value={admission.id}>{admission.admission_reference}</option>)}</select><ChevronDown size={15} /></div><label className="field-label" htmlFor="evidence-answer-mode">ANSWER MODE</label><div className="select-wrap"><select id="evidence-answer-mode" value={evidenceAnswerMode} onChange={(event) => setEvidenceAnswerMode(event.target.value as 'evidence_only' | 'model_assisted')}><option value="evidence_only">Evidence only</option><option value="model_assisted">Model-assisted answer (human review)</option></select><ChevronDown size={15} /></div>{evidenceAnswerMode === 'model_assisted' && <p className="workflow-help">Uses the current {mode} route from Model routing. In manual mode, choose a provider and model there first.</p>}<label className="field-label" htmlFor="evidence-question">QUESTION OR TOPIC</label><textarea id="evidence-question" className="evidence-question-input" minLength={3} maxLength={500} required placeholder="For example: What medications are mentioned in the discharge note?" value={evidenceQuestion} onChange={(event) => setEvidenceQuestion(event.target.value)} /><div className="question-count">{evidenceQuestion.length}/500 characters</div>{evidenceError && <div className="form-error"><AlertTriangle size={15} />{evidenceError}</div>}<button className="button button-dark full" type="submit" disabled={evidenceLoading || !evidencePatientId || evidenceQuestion.trim().length < 3}>{evidenceLoading ? 'Searching source pages…' : <><Search size={15} /> Search patient evidence</>}</button><div className="evidence-boundary"><ShieldCheck size={15} /><span>Patient filtering is enforced by the API. Model-assisted answers are optional drafts that must be reviewed against the citations.</span></div></form>
        <section className="surface-card evidence-results"><div className="section-heading"><div><div className="section-kicker">RETRIEVAL RESULTS</div><h3>{evidenceResult ? `${evidenceResult.citations.length} source ${evidenceResult.citations.length === 1 ? 'passage' : 'passages'}` : 'Evidence matches'}</h3><p>{evidenceResult ? `For “${evidenceResult.question}”` : 'Citations will appear here after a search.'}</p></div>{evidenceResult && <span className={`evidence-result-state ${evidenceResult.no_answer ? 'none' : ''}`}>{evidenceResult.no_answer ? 'NO MATCH' : 'SOURCES FOUND'}</span>}</div>{evidenceLoading ? <div className="empty-state loading-state"><span className="loading-spinner" /><strong>Searching the selected patient’s documents…</strong></div> : !evidenceResult ? <div className="empty-state evidence-empty"><div className="empty-icon"><BookOpenCheck size={22} /></div><strong>Search a patient’s records</strong><span>Only processed documents attached to your selected patient are searched.</span></div> : evidenceResult.no_answer ? <div className="no-evidence-state"><span className="no-evidence-icon"><FileSearch size={20} /></span><strong>No supporting text found</strong><p>{evidenceResult.message}</p><small>Try another phrase, or check that the patient has a text-processed document.</small></div> : <><div className="evidence-disclosure"><CheckCircle2 size={15} /><span>{evidenceResult.message}<small>{evidenceResult.retrieval_mode} · {evidenceResult.embedding_model}</small></span></div>{evidenceResult.answer && <article className="surface-card workflow-panel"><div className="section-kicker">MODEL-ASSISTED DRAFT · HUMAN REVIEW REQUIRED</div><h3>{evidenceResult.execution_status} · {evidenceResult.model_provider} / {evidenceResult.model} · {evidenceResult.latency_ms} ms</h3><p>{evidenceResult.answer}</p><small>{evidenceResult.latency_ms} ms · {evidenceResult.input_tokens ?? '—'} in / {evidenceResult.output_tokens ?? '—'} out · {evidenceResult.estimated_cost}{evidenceResult.fallback_used ? ' · fallback used' : ''}<br />{evidenceResult.routing_reason}</small></article>}<div className="citation-list">{evidenceResult.citations.map((citation, index) => <article className="citation-card" key={`${citation.document_id}-${citation.page_number}-${citation.chunk_index}`}><div className="citation-head"><span className="citation-index">{String(index + 1).padStart(2, '0')}</span><span className="citation-source"><strong>{citation.filename}</strong><small>Page {citation.page_number} · {citation.extraction_method.replace('_', ' ')}</small></span><span className="citation-score" title="A retrieval ranking score, not a confidence or accuracy score">{Math.round(citation.score * 100)}%</span></div><div className="citation-score-track"><span style={{ width: `${Math.min(100, Math.round(citation.score * 100))}%` }} /></div><blockquote>{citation.snippet}</blockquote><button className="text-link citation-open" onClick={() => openCitation(citation)}><FileSearch size={14} /> Open source page <ArrowRight size={14} /></button></article>)}</div></>}</section></div>
      <div className="privacy-note"><ShieldCheck size={17} /><span><strong>Retrieval is not clinical interpretation.</strong> This screen finds source text; later model-generated responses must remain grounded in citations and require clinician review.</span></div>
    </>

    if (activeNav === 'Documents') return <>
      <div className="section-hero documents-hero"><div><span className="section-kicker">MILESTONE 3 · DOCUMENT INTELLIGENCE</span><h2>Document library</h2><p>Add a synthetic PDF or image to a patient record, extract text, and inspect its page-level source references.</p></div><span className="milestone-badge"><FileSearch size={14} /> Local processing</span></div>
      <div className="document-work-grid"><form className="surface-card document-upload-card" onSubmit={uploadDocument}><div className="section-heading"><div><div className="section-kicker">NEW SOURCE</div><h3>Upload a document</h3><p>Supported formats: PDF, PNG, JPG · Maximum 15 MB</p></div><span className="metric-icon blue"><Upload size={17} /></span></div><label className="field-label" htmlFor="document-patient">PATIENT RECORD</label><div className="select-wrap"><select id="document-patient" value={documentPatientId} onChange={(event) => { setDocumentPatientId(event.target.value); setDocumentAdmissionId('') }} required disabled={!patients.length}><option value="">Select a synthetic patient</option>{patients.map((patient) => <option key={patient.id} value={patient.id}>{patient.display_name} · {patient.patient_code}</option>)}</select><ChevronDown size={15} /></div><label className="field-label" htmlFor="document-admission">LINK TO ADMISSION <span className="optional-label">OPTIONAL</span></label><div className="select-wrap"><select id="document-admission" value={documentAdmissionId} onChange={(event) => setDocumentAdmissionId(event.target.value)} disabled={!documentPatientId}><option value="">No admission link</option>{admissions.filter((admission) => String(admission.patient_id) === documentPatientId).map((admission) => <option key={admission.id} value={admission.id}>{admission.admission_reference}</option>)}</select><ChevronDown size={15} /></div><label className={`file-dropzone ${documentFile ? 'has-file' : ''}`} htmlFor="document-file"><input id="document-file" type="file" accept="application/pdf,image/png,image/jpeg,.pdf,.png,.jpg,.jpeg" onChange={(event) => { setDocumentFile(event.target.files?.[0] ?? null); setDocumentUploadError('') }} /><span className="drop-icon"><Upload size={19} /></span><strong>{documentFile ? documentFile.name : 'Choose a PDF or image'}</strong><small>{documentFile ? `${(documentFile.size / (1024 * 1024)).toFixed(2)} MB · Ready for upload` : 'Browse your computer · Files are stored locally'}</small></label>{documentUploadError && <div className="form-error"><AlertTriangle size={15} />{documentUploadError}</div>}<button className="button button-primary full" type="submit" disabled={documentUploading || !documentFile || !documentPatientId}>{documentUploading ? 'Extracting document…' : <><Upload size={15} /> Upload and extract</>}</button><div className="upload-safety"><ShieldCheck size={15} /> Synthetic records only. Never upload real patient data.</div></form><article className="surface-card extraction-info-card"><div className="safety-heading"><span className="safety-icon"><FileSearch size={18} /></span><div><div className="section-kicker">SOURCE TRACEABILITY</div><h3>Text stays tied to its page</h3></div></div><p>Extracted content is stored page by page so later evidence search can cite where a statement came from.</p><div className="extract-step"><span>01</span><div><strong>Validate</strong><small>File signature, size, type and page count</small></div><CheckCircle2 size={15} /></div><div className="extract-step"><span>02</span><div><strong>Extract</strong><small>PDF text extraction with optional local OCR</small></div><CheckCircle2 size={15} /></div><div className="extract-step"><span>03</span><div><strong>Reference</strong><small>Page number and extraction warnings retained</small></div><CheckCircle2 size={15} /></div><div className="ocr-note"><strong>OCR availability</strong><span>Text-based PDFs work immediately. Scanned PDFs and images need the free Tesseract OCR engine installed on this computer.</span></div></article></div>
      <article className="surface-card dedicated-card document-library"><div className="section-heading"><div><div className="section-kicker">PATIENT SOURCE FILES</div><h3>Uploaded documents <span className="heading-count">{documents.length}</span></h3><p>Open a file to inspect extracted text and page-level citations.</p></div><button className="button button-outline small" onClick={() => void loadDocuments()}><Activity size={14} /> Refresh</button></div>{documentsError && <div className="inline-error"><AlertTriangle size={16} /><span>{documentsError}</span><button onClick={() => void loadDocuments()}>Retry</button></div>}{documentsLoading ? <div className="empty-state loading-state"><span className="loading-spinner" /><strong>Loading document library…</strong></div> : documents.length === 0 ? <div className="empty-state"><div className="empty-icon"><FileText size={22} /></div><strong>No documents yet</strong><span>Upload a synthetic file above to start document processing.</span></div> : <div className="document-list">{documents.map((document) => { const patient = patients.find((entry) => entry.id === document.patient_id); return <div className="document-item" key={document.id}><span className="document-type-icon">{document.media_type === 'application/pdf' ? <FileText size={18} /> : <FileSearch size={18} />}</span><span className="document-main"><strong>{document.original_filename}</strong><small>{patient?.display_name ?? `Patient #${document.patient_id}`} · {(document.file_size / (1024 * 1024)).toFixed(2)} MB · {shortDate(document.created_at.slice(0, 10))}</small></span><span className={`document-status ${document.status}`}>{document.status === 'processed' ? 'TEXT READY' : 'OCR NEEDED'}</span><button className="button button-outline small" onClick={() => void openDocumentEvidence(document.id)}>{expandedDocument === document.id ? 'Hide pages' : 'View pages'}</button>{expandedDocument === document.id && <div className="document-pages">{document.processing_message && <div className="processing-message"><Activity size={14} />{document.processing_message}</div>}{(document.pages ?? []).map((page) => <article className="source-page" key={page.page_number}><div className="source-page-head"><strong>Page {page.page_number}</strong><span>{page.extraction_method.replace('_', ' ')}</span></div>{page.warning && <div className="page-warning"><AlertTriangle size={13} />{page.warning}</div>}{page.extracted_text ? <pre>{page.extracted_text}</pre> : <p className="no-page-text">No extractable text found on this page.</p>}</article>)}</div>}</div>})}</div>}</article>
      <div className="privacy-note"><ShieldCheck size={17} /><span><strong>Privacy and research use</strong> Uploaded files and extracted text stay in this local development database and storage folder. Use synthetic material only.</span></div>
    </>

    if (activeNav === 'Summary review') return <>
      <div className="section-hero"><div><span className="section-kicker">MILESTONES 6–7 · DRAFTS WITH PROVENANCE</span><h2>Summary review</h2><p>Generate an extractive or model-assisted draft, edit source-linked sections and keep the approval decision with a clinician.</p></div><span className="milestone-badge"><FileCheck2 size={14} /> Human review required</span></div>
      <div className="surface-card workflow-panel"><div className="section-heading"><div><div className="section-kicker">NEW DRAFT</div><h3>Choose a patient record</h3><p>Only processed source pages can be used.</p></div></div><div className="workflow-controls"><select className="modal-select" value={summaryPatientId} onChange={(event) => setSummaryPatientId(event.target.value)}><option value="">Select patient</option>{patients.map((item) => <option key={item.id} value={item.id}>{item.display_name} · {item.patient_code}</option>)}</select><select className="modal-select" value={summaryMode} onChange={(event) => setSummaryMode(event.target.value as 'evidence_only' | 'model')}><option value="evidence_only">Evidence-only source draft</option><option value="model">Model-assisted, source-checked</option></select><button className="button button-primary" onClick={() => void generateSummary()} disabled={summaryBusy || !summaryPatientId}>{summaryBusy ? 'Preparing draft…' : 'Generate draft'}</button></div>{summaryMode === 'model' && <p className="workflow-help">Uses the selected routing mode and configured model. If none is available, the request reports unavailable and does not quietly substitute a provider.</p>}{workflowError && activeNav === 'Summary review' && <div className="route-error"><AlertTriangle size={15} />{workflowError}</div>}</div>
      <div className="workflow-columns"><article className="surface-card workflow-panel"><div className="section-heading"><div><div className="section-kicker">DRAFT QUEUE</div><h3>Recent summaries</h3><p>Drafts remain pending until a clinician reviews them.</p></div><span className="heading-count">{summaries.length}</span></div>{summaries.length === 0 ? <div className="empty-state"><FileCheck2 size={22} /><strong>No drafts yet</strong><span>Generate a draft from a patient with processed documents.</span></div> : summaries.map((item) => <button key={item.id} className={`workflow-list-row ${selectedSummaryId === item.id ? 'selected' : ''}`} onClick={() => setSelectedSummaryId(item.id)}><span><strong>Summary #{item.id}</strong><small>Patient #{item.patient_id} · v{item.version} · {item.generation_mode}</small></span><em className={`workflow-status ${item.status}`}>{item.status.replace('_', ' ')}</em></button>)}</article>
        <article className="surface-card workflow-panel"><div className="section-heading"><div><div className="section-kicker">SOURCE-LINKED CONTENT</div><h3>{selectedSummary ? `Draft #${selectedSummary.id}` : 'Select a draft'}</h3><p>{selectedSummary ? `Version ${selectedSummary.version} · ${selectedSummary.status}` : 'Generated sections appear here with page references.'}</p>{selectedSummary?.generation_mode === 'model' && <p className="workflow-help">Execution: success · {selectedSummary.generation_provider} / {selectedSummary.generation_model} · {selectedSummary.generation_latency_ms} ms · {selectedSummary.generation_input_tokens ?? '—'} in / {selectedSummary.generation_output_tokens ?? '—'} out · {selectedSummary.generation_cost_estimate}{selectedSummary.generation_fallback_used ? ' · fallback used' : ''}<br />{selectedSummary.generation_reason}</p>}</div>{selectedSummary && <button className="button button-outline small" onClick={() => void saveSummaryEdits()} disabled={summaryBusy || selectedSummary.status === 'approved' || selectedSummary.status === 'rejected'}>Save edits</button>}</div>
          {verificationError && <div className="route-error"><AlertTriangle size={15} />{verificationError}</div>}
          {!selectedSummary ? <div className="empty-state"><BookOpenCheck size={21} /><strong>Evidence first</strong><span>Unreported information stays in the missing-information list.</span></div> : <><div className="summary-sections">{Object.entries(selectedSummary.content).filter(([, value]) => Array.isArray(value) && value.length > 0 && typeof value[0] === 'object').map(([section, value]) => <section className="summary-section" key={section}><h4>{section.replace(/_/g, ' ')}</h4>{(value as SummaryStatement[]).map((statement, index) => <div className="summary-statement" key={`${section}-${index}`}><textarea aria-label={`Edit ${section} statement`} value={statement.text} onChange={(event) => updateSummaryText(section, index, event.target.value)} disabled={selectedSummary.status === 'approved' || selectedSummary.status === 'rejected'} /><div className="citation-tags">{statement.citations.map((citation) => <span key={`${citation.source_type}-${citation.document_id}-${citation.page_number}`}>{citation.source_type === 'patient_record' ? 'Patient record' : citation.source_type === 'admission_record' ? 'Admission record' : `${citation.filename} · p.${citation.page_number}`}</span>)}</div></div>)}</section>)}</div><div className="summary-alerts"><strong>Missing information</strong><ul>{((selectedSummary.content.missing_information as unknown[] | undefined) ?? []).map((item, index) => { const text = typeof item === 'string' ? item : item && typeof item === 'object' && 'text' in item && typeof item.text === 'string' ? item.text : 'Unspecified missing information'; return <li key={`${index}-${text}`}>{text}</li> })}</ul><strong>Contradictions</strong><ul>{((selectedSummary.content.contradictions as unknown[] | undefined) ?? []).map((item, index) => { const text = typeof item === 'string' ? item : item && typeof item === 'object' && 'text' in item && typeof item.text === 'string' ? item.text : 'Unspecified contradiction'; return <li key={`${index}-${text}`}>{text}</li> })}</ul></div><div className="verification-list"><strong>Claim checks</strong>{selectedSummary.verification.map((item,index) => <div key={`${item.category}-${index}`}><span className={`workflow-status ${item.status}`}>{item.status.replace('_',' ')}</span><small>{item.category.replace(/_/g,' ')} · {item.claim}<br />Execution: {item.execution_status} · {item.model_provider} / {item.model} · {item.latency_ms} ms · {item.input_tokens ?? '—'} in / {item.output_tokens ?? '—'} out · {item.estimated_cost}{item.fallback_used ? ' · fallback used' : ''}<br />{item.routing_reason}</small></div>)}</div>{selectedSummary.generation_mode === 'model' && <div className="workflow-controls">{mode === 'manual' && <><select className="modal-select" value={verifierProvider} onChange={(event) => { setVerifierProvider(event.target.value); setVerifierModel('') }}><option value="">Choose independent verifier</option>{providers.filter((item) => item.configured && item.healthy && item.free_policy_eligible && item.models.length > 0).map((item) => <option key={item.provider} value={item.provider}>{item.label}</option>)}</select><select className="modal-select" value={verifierModel} onChange={(event) => setVerifierModel(event.target.value)}><option value="">Choose verifier model</option>{(providers.find((item) => item.provider === verifierProvider)?.models ?? []).map((name) => <option key={name} value={name}>{name}</option>)}</select></>}{mode === 'automatic' && <span className="workflow-help">Automatic mode selects a different healthy free-policy model and excludes the summary generator.</span>}<button className="button button-outline" onClick={() => void verifySummary()} disabled={summaryBusy || (mode === 'manual' && (!verifierProvider || !verifierModel))}>{summaryBusy ? 'Verifying claims…' : mode === 'automatic' ? 'Automatically verify with an independent model' : 'Compare with selected model'}</button></div>}<label className="field-label" htmlFor="summary-review-note">REVIEW NOTE</label><textarea id="summary-review-note" className="evidence-question-input" value={summaryReviewNote} onChange={(event) => setSummaryReviewNote(event.target.value)} /><div className="workflow-controls"><button className="button button-outline" onClick={() => void saveSummaryEdits()} disabled={summaryBusy || selectedSummary.status === 'approved' || selectedSummary.status === 'rejected'}>Save edits · v{selectedSummary.version}</button><button className="button button-outline" onClick={() => void reviewSummary('request_revision')} disabled={summaryBusy || !['clinician','administrator'].includes(currentUser.role)}>Request revision</button><button className="button button-outline" onClick={() => void reviewSummary('reject')} disabled={summaryBusy || !['clinician','administrator'].includes(currentUser.role)}>Reject</button><button className="button button-primary" onClick={() => void reviewSummary('approve')} disabled={summaryBusy || !['clinician','administrator'].includes(currentUser.role)}>Clinician approval</button></div>{!['clinician','administrator'].includes(currentUser.role) && <p className="workflow-help">Your role can prepare and edit drafts. Clinician or administrator authorization is required for approval.</p>}</>}
        </article></div><div className="privacy-note"><ShieldCheck size={17} /><span><strong>Academic prototype</strong> A source match is not clinical validation; use synthetic data and require qualified human review.</span></div>
    </>

    if (activeNav === 'Evaluations') return <>
      <div className="section-hero"><div><span className="section-kicker">MILESTONE 9 · ROUTING AND SAFETY SCENARIOS</span><h2>Evaluation lab</h2><p>Run repeatable fixture-based checks and review the expected and actual behavior. Blocked cases remain visible.</p></div><button className="button button-primary" onClick={() => void runEvaluations()} disabled={evaluationBusy}>{evaluationBusy ? 'Running scenarios…' : 'Run all 12 evaluations'}</button></div>
      {workflowError && activeNav === 'Evaluations' && <div className="route-error">{workflowError}</div>}<div className="evaluation-grid">{evaluationCases.length === 0 ? <article className="surface-card workflow-panel evaluation-empty"><FlaskConical size={26} /><h3>Evaluation results will appear here</h3><p>Live-provider and independent-model checks can be blocked when credentials or providers are unavailable.</p></article> : evaluationCases.map((item) => <article className="surface-card evaluation-card" key={item.test_id}><div className="evaluation-card-head"><span>{item.test_id}</span><em className={`workflow-status ${item.status.toLowerCase()}`}>{item.status}</em></div><h3>{item.description}</h3><div className="evaluation-detail"><strong>Expected</strong><pre>{JSON.stringify(item.expected, null, 2)}</pre></div><div className="evaluation-detail"><strong>Observed</strong><pre>{JSON.stringify(item.actual, null, 2)}</pre></div>{item.error_info && <p className="workflow-help">{item.error_info}</p>}</article>)}</div><div className="privacy-note"><ShieldCheck size={17} /><span><strong>Honest evaluation</strong> PASS requires the expected behavior; BLOCKED means required independent providers or live failure injection were not available.</span></div>
    </>

    if (activeNav === 'X-ray research') return <>
      <div className="section-hero"><div><span className="section-kicker">MILESTONE 8 · SEPARATE RESEARCH WORKFLOW</span><h2>Chest X-ray research</h2><p>DenseNet121 study with patient-level dataset splits and Grad-CAM. No output is a diagnosis.</p></div><span className="milestone-badge"><Activity size={14} /> Research only</span></div>
      <div className="workflow-columns"><article className="surface-card workflow-panel"><div className="section-heading"><div><div className="section-kicker">LOCAL MODEL</div><h3>Research inference</h3><p>PNG/JPEG images are processed only when a trained checkpoint and optional vision dependencies exist.</p></div></div><input type="file" accept="image/png,image/jpeg" onChange={(event) => { setXrayFile(event.target.files?.[0] ?? null); setXrayResult(null) }} /><button className="button button-dark full" onClick={() => void runXray()} disabled={xrayBusy || !xrayFile}>{xrayBusy ? 'Running on local model…' : 'Run research prediction'}</button><button className="button button-outline" onClick={async () => { try { const r = await fetch(`${API}/vision/status`, { headers: { Authorization: `Bearer ${accessToken}` } }); const d = await r.json(); setXrayStatus(r.ok ? `${d.architecture}: checkpoint ${d.checkpoint_available ? 'available' : 'not installed'}.` : d.detail || `Status check failed (${r.status}).`) } catch { setXrayStatus('Could not reach the vision API.') } }}>Check model status</button><p className="workflow-help">{xrayStatus}</p>{workflowError && activeNav === 'X-ray research' && <div className="route-error">{workflowError}</div>}</article>
        <article className="surface-card workflow-panel"><div className="section-heading"><div><div className="section-kicker">MODEL OUTPUT</div><h3>Prediction and Grad-CAM</h3></div></div>{!xrayResult ? <div className="empty-state"><Activity size={22} /><strong>No inference result</strong><span>If the checkpoint is absent, the API reports the missing prerequisite and returns no simulated prediction.</span></div> : <><img className="xray-heatmap" alt="Grad-CAM research heatmap overlay" src={`data:image/png;base64,${xrayResult.gradcam_png_base64}`} /><div className="evaluation-detail"><pre>{JSON.stringify(xrayResult.predictions, null, 2)}</pre></div><div className="workflow-help">{xrayResult.limitations.join(' ')}</div></>}</article></div><div className="privacy-note"><ShieldCheck size={17} /><span><strong>Data requirement</strong> The NIH ChestX-ray14 dataset must be obtained under its terms, then trained with the supplied patient-grouped split script before inference becomes available.</span></div>
    </>

    if (activeNav === 'Audit') return <>
      <div className="section-hero"><div><span className="section-kicker">MILESTONES 5–10 · TRACEABLE OPERATIONS</span><h2>Audit and usage</h2><p>Review metadata for summaries, approvals, evaluations, provider outcomes and record changes.</p></div><button className="button button-outline" onClick={() => void loadAudit()}><Activity size={15} /> Refresh events</button></div>{auditError && <div className="route-error">{auditError}</div>}<article className="surface-card workflow-panel"><div className="patient-table-wrap"><table className="patient-table"><thead><tr><th>TIME</th><th>ACTION</th><th>RESOURCE</th><th>REFERENCE</th></tr></thead><tbody>{auditEvents.map((event) => <tr key={event.id}><td>{new Date(event.created_at).toLocaleString()}</td><td>{event.action}</td><td>{event.resource_type}</td><td>{event.resource_id ?? '—'}</td></tr>)}</tbody></table></div>{auditEvents.length === 0 && <div className="empty-state"><ShieldCheck size={22} /><strong>No visible events</strong><span>Administrators can load the protected audit trail.</span></div>}</article><div className="privacy-note"><LockKeyhole size={17} /><span><strong>Restricted view</strong> Only administrators can read the audit event list; clinical note text and prompts are not stored in normal audit details.</span></div>
    </>

    return <div className="surface-card settings-workspace"><div className="section-hero"><div><span className="section-kicker">WORKSPACE PREFERENCES</span><h2>Settings</h2><p>Account and local environment details for this development workspace.</p></div><Settings2 size={22} color="#5790c9" /></div><div className="settings-row"><span className="settings-row-icon"><UserRound size={17} /></span><span><small>Signed in as</small><strong>{currentUser.display_name}</strong></span></div><div className="settings-row"><span className="settings-row-icon"><ShieldCheck size={17} /></span><span><small>Workspace role</small><strong>{currentUser.role.replace(/_/g, ' ')}</strong></span></div><div className="settings-row"><span className="settings-row-icon"><Activity size={17} /></span><span><small>API status</small><strong>{backend === 'connected' ? 'Connected' : backend === 'checking' ? 'Checking' : 'Offline'}</strong></span></div><div className="settings-row"><span className="settings-row-icon"><LockKeyhole size={17} /></span><span><small>Data guidance</small><strong>Synthetic records only</strong></span></div><button className="button button-outline" onClick={() => void signOut()}><LogOut size={15} /> Sign out</button></div>
  }

  if (!accessToken || !currentUser) return (
    <div className="auth-shell">
      <div className="auth-decoration auth-decoration-one" /><div className="auth-decoration auth-decoration-two" />
      <section className="auth-card">
        <a className="brand auth-brand" href="#signin"><span className="brand-mark"><HeartPulse size={21} strokeWidth={2.5} /></span><span><strong>MedGuard <em>AI</em></strong><small>Clinical intelligence</small></span></a>
        <div className="auth-kicker"><ShieldCheck size={14} /> SECURE CLINICAL WORKSPACE</div>
        <h1>{authMode === 'login' ? 'Welcome back' : 'Create your workspace account'}</h1>
        <p className="auth-intro">Sign in to manage synthetic patient records and continue the documentation workflow.</p>
        <form onSubmit={submitAuth} className="auth-form">
          {authMode === 'register' && <><label htmlFor="auth-name">Display name</label><input id="auth-name" required minLength={2} maxLength={120} autoComplete="name" placeholder="Your name" value={authName} onChange={(event) => setAuthName(event.target.value)} /></>}
          <label htmlFor="auth-email">Email address</label><input id="auth-email" required type="email" autoComplete="username" placeholder="name@example.com" value={authEmail} onChange={(event) => setAuthEmail(event.target.value)} />
          <label htmlFor="auth-password">Password</label><input id="auth-password" required type="password" minLength={authMode === 'register' ? 12 : 1} maxLength={128} autoComplete={authMode === 'login' ? 'current-password' : 'new-password'} placeholder={authMode === 'register' ? 'At least 12 characters' : 'Enter your password'} value={authPassword} onChange={(event) => setAuthPassword(event.target.value)} />
          {authError && <div className="form-error"><AlertTriangle size={15} />{authError}</div>}
          <button type="submit" className="button button-primary auth-submit" disabled={authLoading}>{authLoading ? 'Please wait…' : authMode === 'login' ? 'Sign in' : 'Create staff account'}<ArrowRight size={16} /></button>
        </form>
        <div className="auth-switch">{authMode === 'login' ? 'New to MedGuard AI?' : 'Already have an account?'} <button onClick={() => { setAuthMode(authMode === 'login' ? 'register' : 'login'); setAuthError('') }}>{authMode === 'login' ? 'Create an account' : 'Sign in'}</button></div>
        {authMode === 'register' && <div className="auth-role-note"><ShieldCheck size={14} /> Public registration creates a records-staff account. An administrator assigns clinician and reviewer roles.</div>}
        <div className="auth-safety">Synthetic data only · Academic prototype · Not for clinical decision-making</div>
      </section>
    </div>
  )

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <a className="brand" href="#overview" onClick={() => setActiveNav('Overview')}>
          <span className="brand-mark"><HeartPulse size={21} strokeWidth={2.5} /></span>
          <span><strong>MedGuard <em>AI</em></strong><small>Clinical intelligence</small></span>
        </a>
        <div className="sidebar-label">WORKSPACE</div>
        <nav className="side-nav" aria-label="Main navigation">
          {navItems.map(({ label, icon: Icon, status }) => (
            <button key={label} className={`nav-item ${activeNav === label ? 'active' : ''}`} onClick={() => selectNavigation(label)}>
              <Icon size={17} /><span>{label}</span>
              {status === 'next' && <span className="nav-tag">NEXT</span>}
              {status === 'planned' && <span className="nav-dot" title="Planned" />}
            </button>
          ))}
        </nav>
        <div className="sidebar-spacer" />
        <div className="privacy-card">
          <div className="privacy-icon"><ShieldCheck size={17} /></div>
          <strong>Privacy first</strong>
          <p>Use synthetic records in this research prototype. Do not upload identifiable patient data.</p>
          <span><span className="status-dot green" /> Local development</span>
        </div>
        <button className={`nav-item settings-link ${activeNav === 'Settings' ? 'active' : ''}`} onClick={() => selectNavigation('Settings')}><Settings2 size={17} /><span>Settings</span><ArrowRight size={14} /></button>
        <div className="sidebar-foot">MEDGUARD AI <span>·</span> ACADEMIC PROTOTYPE</div>
      </aside>

      <div className="main-column">
        <header className="topbar">
          <button className="mobile-menu icon-button" aria-label="Open navigation" aria-expanded={mobileNavOpen} onClick={() => setMobileNavOpen((open) => !open)}><Menu size={19} /></button>
          {mobileNavOpen && <div className="mobile-nav-overlay" role="presentation" onMouseDown={(event) => { if (event.target === event.currentTarget) setMobileNavOpen(false) }}><div className="mobile-nav-drawer"><div className="mobile-drawer-head"><strong>MedGuard <em>AI</em></strong><button className="icon-button" onClick={() => setMobileNavOpen(false)} aria-label="Close navigation"><X size={18} /></button></div><div className="sidebar-label">WORKSPACE</div>{navItems.map(({ label, icon: Icon, status }) => <button key={label} className={`nav-item ${activeNav === label ? 'active' : ''}`} onClick={() => selectNavigation(label)}><Icon size={17} /><span>{label}</span>{status === 'next' && <span className="nav-tag">NEXT</span>}{status === 'planned' && <span className="nav-dot" title="Planned" />}</button>)}</div></div>}
          <div className="crumb"><span>Workspace</span><ChevronRight size={14} /><strong>{activeNav}</strong></div>
          <label className="global-search"><Search size={16} /><input aria-label="Search patient records" placeholder="Search patient records…" value={searchText} onChange={(event) => { setSearchText(event.target.value); setActiveNav('Patients') }} /><kbd>⌘ K</kbd></label>
          <div className="top-actions">
            <span className={`connection-pill ${backend}`}><span className={`status-dot ${backend === 'connected' ? 'green' : backend === 'unavailable' ? 'red' : 'amber'}`} />{backend === 'connected' ? 'API connected' : backend === 'checking' ? 'Connecting' : 'API offline'}</span>
            <button className="icon-button" aria-label="Notifications" onClick={() => setNotice('No new system notifications.')}><Bell size={18} /><i /></button>
            <button className="profile-chip" onClick={() => void signOut()} title="Sign out"><span className="avatar clinician"><Stethoscope size={17} /></span><span className="profile-copy"><strong>{currentUser.display_name}</strong><small>{currentUser.role.replace(/_/g, ' ')}</small></span><LogOut size={14} /></button>
          </div>
        </header>

        <main className="content" id="overview">
          <div className="page-heading">
            <div><div className="eyebrow"><span className="eyebrow-line" /> {activeNav === 'Overview' ? 'CLINICAL DOCUMENTATION WORKSPACE' : 'MEDGUARD AI WORKSPACE'}</div><h1>{activeNav === 'Overview' ? <>Good morning, {currentUser.display_name.split(' ')[0]} <span>👋</span></> : activeNav}</h1><p>{activeNav === 'Overview' ? 'Review records, check system readiness, and prepare for evidence-grounded documentation.' : `A focused workspace for ${activeNav.toLowerCase()} workflows.`}</p></div>
            <div className="page-date"><Clock3 size={15} /><span>Local development</span><span className="date-divider" />{new Intl.DateTimeFormat('en', { weekday: 'short', day: 'numeric', month: 'short' }).format(new Date())}</div>
          </div>

          {activeNav === 'Overview' ? <>
          <section className="hero-panel">
            <div className="hero-copy">
              <div className="hero-kicker"><Sparkles size={14} /> EVIDENCE BEFORE GENERATION</div>
              <h2>Clinical notes with a<br /><span>clear evidence trail.</span></h2>
              <p>MedGuard organizes patient records and is being built to trace each important statement back to its source. Generated summaries will remain drafts for clinician review.</p>
              <div className="hero-actions"><button className="button button-primary" onClick={() => { setPatientModal(true); setPatientError('') }}><Plus size={17} /> Add synthetic patient</button><button className="button button-quiet" onClick={() => document.getElementById('model-routing')?.scrollIntoView({ behavior: 'smooth' })}>Explore model routing <ArrowRight size={16} /></button></div>
            </div>
            <div className="hero-art" aria-hidden="true">
              <div className="orbit orbit-one" /><div className="orbit orbit-two" />
              <div className="hero-document"><div className="doc-top"><span className="doc-symbol"><FileCheck2 size={19} /></span><span><b>Evidence record</b><small>Source-linked workflow</small></span><span className="doc-check"><Check size={14} /></span></div><div className="doc-rule long" /><div className="doc-rule" /><div className="doc-rule short" /><div className="doc-citation"><span className="citation-dot" /> Source citation <span>Page reference</span></div></div>
              <div className="floating-shield"><ShieldCheck size={22} /><span>Human review<br /><b>required</b></span></div>
              <div className="floating-sparkle"><Sparkles size={16} /></div>
            </div>
          </section>

          <section className="metric-grid" aria-label="Workspace metrics">
            <article className="metric-card"><div className="metric-top"><span className="metric-icon blue"><Users size={18} /></span><span className="metric-label">Patient records</span><span className="metric-info" title="Live count from the backend">i</span></div><div className="metric-value">{patients.length}<span className="metric-unit">records</span></div><div className="metric-foot"><span className="metric-note"><span className="status-dot green" /> Live database count</span><ArrowUpRight size={15} className="metric-arrow" /></div></article>
            <article className="metric-card"><div className="metric-top"><span className="metric-icon teal"><ClipboardList size={18} /></span><span className="metric-label">Active admissions</span><span className="metric-info" title="Live count from the backend">i</span></div><div className="metric-value">{admissions.filter((admission) => admission.status === 'open').length}<span className="metric-unit">open</span></div><div className="metric-foot"><span className="metric-note"><span className="status-dot green" /> Linked to patient records</span><ArrowUpRight size={15} className="metric-arrow" /></div></article>
            <article className="metric-card"><div className="metric-top"><span className="metric-icon violet"><FileText size={18} /></span><span className="metric-label">Documents stored</span><span className="metric-info" title="Live count from the document API">i</span></div><div className="metric-value">{documents.length}<span className="metric-unit">files</span></div><div className="metric-foot"><span className="metric-note"><span className="status-dot green" /> Page-level source tracking</span><ArrowUpRight size={15} className="metric-arrow" /></div></article>
            <article className="metric-card"><div className="metric-top"><span className="metric-icon amber"><BrainCircuit size={18} /></span><span className="metric-label">Eligible AI providers</span><span className="metric-info" title="Provider availability reported by the backend">i</span></div><div className="metric-value">{readyCount}<span className="metric-unit">available</span></div><div className="metric-foot"><span className="metric-note"><span className={`status-dot ${readyCount ? 'green' : 'amber'}`} /> Free-only policy</span><ArrowUpRight size={15} className="metric-arrow" /></div></article>
          </section>

          <section className="primary-grid">
            <article className="surface-card patient-card" id="patient-records">
              <div className="section-heading"><div><div className="section-kicker">RECORDS</div><h3>Recent patient records</h3><p>Only synthetic records should be used during development.</p></div><button className="button button-outline small" onClick={() => { setPatientModal(true); setPatientError('') }}><Plus size={15} /> Add patient</button></div>
              {patientLoadError ? <div className="inline-error"><AlertTriangle size={17} /><span>{patientLoadError}</span><button onClick={() => void loadPatients()}>Retry</button></div> : patientsLoading ? <div className="empty-state loading-state"><span className="loading-spinner" /><strong>Loading patient records…</strong></div> : patients.length === 0 ? <div className="empty-state"><div className="empty-icon"><Users size={22} /></div><strong>No patient records yet</strong><span>Create a synthetic record to begin the patient-management workflow.</span><button className="button button-primary small" onClick={() => { setPatientModal(true); setPatientError('') }}><Plus size={15} /> Create first record</button></div> : <>
                <div className="patient-table-wrap"><table className="patient-table"><thead><tr><th>PATIENT</th><th>RECORD ID</th><th>DATE OF BIRTH</th><th>ADMISSIONS</th><th /></tr></thead><tbody>{filteredPatients.slice(0, 6).map((patient) => { const count = admissions.filter((admission) => admission.patient_id === patient.id).length; return <tr key={patient.id}><td><div className="patient-name"><span className="avatar patient-avatar">{initials(patient.display_name)}</span><span><strong>{patient.display_name}</strong><small>Patient record</small></span></div></td><td><span className="record-code">{patient.patient_code}</span></td><td>{shortDate(patient.date_of_birth)}</td><td><span className="not-linked">{count ? `${count} record${count === 1 ? '' : 's'}` : 'None'}</span></td><td><button className="row-more" aria-label={`Patient ${patient.display_name}`} onClick={() => selectNavigation('Patients')}><ArrowRight size={16} /></button></td></tr>})}</tbody></table></div>
                {filteredPatients.length > 6 && <button className="text-link" onClick={() => selectNavigation('Patients')}>Showing 6 of {filteredPatients.length} matching records <ArrowRight size={14} /></button>}
              </>}
            </article>

            <article className="surface-card routing-card" id="model-routing">
              <div className="section-heading compact"><div><div className="section-kicker">AI CONTROL</div><h3>Model routing</h3><p>Preview a free-eligible provider choice.</p></div><span className="status-pill"><span className="status-dot green" /> FREE ONLY</span></div>
              <div className="mode-toggle" role="group" aria-label="Model selection mode"><button className={mode === 'automatic' ? 'selected' : ''} onClick={() => { setMode('automatic'); setRouteResult(null); setRouteError('') }}><Sparkles size={14} /> Automatic</button><button className={mode === 'manual' ? 'selected' : ''} onClick={() => { setMode('manual'); setRouteResult(null); setRouteError('') }}><Settings2 size={14} /> Manual</button></div>
              <label className="field-label" htmlFor="task-select">TASK</label><div className="select-wrap"><select id="task-select" value={task} onChange={(event) => setTask(event.target.value)}><option value="clinical_extraction">Clinical extraction</option><option value="discharge_summary">Discharge summary draft</option><option value="verification">Claim verification</option><option value="image_analysis">Image analysis</option><option value="document_qa">Document question answering</option></select><ChevronDown size={15} /></div>
              {mode === 'manual' && <div className="manual-fields"><label className="field-label" htmlFor="provider-select">PROVIDER</label><div className="select-wrap"><select id="provider-select" value={provider} onChange={(event) => { setProvider(event.target.value); setModel('') }}><option value="">Choose available provider</option>{providers.map((item) => <option key={item.provider} value={item.provider} disabled={!item.configured || !item.healthy || !item.free_policy_eligible || !item.models.length}>{item.label}{item.configured ? '' : ' · unavailable'}</option>)}</select><ChevronDown size={15} /></div><label className="field-label" htmlFor="model-select">MODEL</label><div className="select-wrap"><select id="model-select" value={model} onChange={(event) => setModel(event.target.value)} disabled={!selectedProvider?.models.length || !selectedProvider.healthy || !selectedProvider.free_policy_eligible}><option value="">Choose installed model</option>{(selectedProvider?.models ?? []).map((item) => <option key={item} value={item}>{item}</option>)}</select><ChevronDown size={15} /></div><div className="provider-note">{selectedProvider?.note ?? 'Only configured, free-policy-eligible models can be selected.'}</div></div>}
              {mode === 'automatic' && <div className="route-explainer"><span className="route-explainer-icon"><BrainCircuit size={16} /></span><span>The backend chooses from providers it reports as available and free-policy eligible. This is currently a <b>route preview</b>, not model execution.</span></div>}
              <button className="button button-dark full" onClick={() => void runRoutePreview()} disabled={routeLoading || (mode === 'manual' && (!provider || !model || !selectedProvider?.configured || !selectedProvider.healthy || !selectedProvider.free_policy_eligible))}>{routeLoading ? 'Checking route…' : 'Preview routing decision'}<ArrowRight size={16} /></button>
              {routeError && <div className="route-error"><AlertTriangle size={15} /><span>{routeError}</span></div>}
              {routeResult && <div className="route-result"><div className="result-head"><CheckCircle2 size={16} /><strong>Backend route preview</strong></div><div className="result-model">{routeResult.provider}<span>/</span>{routeResult.model}</div><p>{routeResult.reason}</p><small>{routeResult.message} · Estimated cost: {routeResult.estimated_cost}</small>{routeResult.fallbacks && routeResult.fallbacks.length > 0 && <small>Fallbacks: {routeResult.fallbacks.map((item) => `${item.provider}/${item.model}`).join(', ')}</small>}</div>}
              <div className="routing-foot"><ShieldCheck size={15} /> No paid provider is called by this preview.</div>
            </article>
          </section>

          <section className="surface-card admission-card" id="admission-records">
            <div className="section-heading"><div><div className="section-kicker">CARE EPISODES</div><h3>Recent admissions</h3><p>Each admission is linked to an active patient record.</p></div><button className="button button-outline small" onClick={() => { setAdmissionDraft({ ...emptyAdmission, patient_id: patients[0] ? String(patients[0].id) : '' }); setAdmissionModal(true); setAdmissionError('') }} disabled={!patients.length || currentUser.role === 'radiologist'}><Plus size={15} /> Add admission</button></div>
            {admissionsLoading ? <div className="empty-state loading-state compact-loading"><span className="loading-spinner" /><strong>Loading admissions…</strong></div> : admissions.length === 0 ? <div className="admission-empty"><ClipboardList size={18} /><span>No admissions recorded yet.</span></div> : <div className="admission-list">{admissions.map((admission) => { const patient = patients.find((item) => item.id === admission.patient_id); return <div className="admission-row" key={admission.id}><span className="admission-icon"><ClipboardList size={16} /></span><span className="admission-main"><strong>{admission.admission_reference}</strong><small>{patient?.display_name ?? 'Patient record'}{admission.department ? ` · ${admission.department}` : ''}</small></span><span className="admission-date">{shortDate(admission.admission_date)}</span><span className={`admission-status ${admission.status}`}>{admission.status}</span></div>})}</div>}
          </section>

          <section className="lower-grid">
            <article className="surface-card readiness-card"><div className="section-heading compact"><div><div className="section-kicker">PROJECT ROADMAP</div><h3>Build progress</h3><p>Implementation is ahead of external model and deployment validation.</p></div><span className="progress-count">07 <span>/ 10</span></span></div><div className="progress-track"><span style={{ width: '70%' }} /></div><div className="roadmap-list"><div className="roadmap-row done"><span className="roadmap-mark"><Check size={12} /></span><span><strong>Foundation through retrieval</strong><small>API, roles, records, documents, OCR path and cited RAG</small></span><em>VERIFIED</em></div><div className="roadmap-row done"><span className="roadmap-mark"><Check size={12} /></span><span><strong>AI drafts, safety & evaluations</strong><small>Provider adapters, source checks, human review and 10 fixtures</small></span><em>IMPLEMENTED</em></div><div className="roadmap-row current"><span className="roadmap-mark">08</span><span><strong>X-ray research & delivery</strong><small>Training code exists; dataset/checkpoint and hosted deployment remain</small></span><em>EXTERNAL INPUT</em></div></div></article>
            <article className="surface-card safety-card"><div className="safety-heading"><span className="safety-icon"><ShieldCheck size={19} /></span><div><div className="section-kicker">SAFETY STANDARD</div><h3>Evidence first. Clinician always.</h3></div></div><p>MedGuard AI supports documentation workflows. It does not diagnose, prescribe, or authorize discharge.</p><div className="safety-points"><div><CheckCircle2 size={15} /><span>Every generated statement should link to a source.</span></div><div><CheckCircle2 size={15} /><span>Missing or conflicting data must stay visible.</span></div><div><CheckCircle2 size={15} /><span>A clinician must review and approve summaries.</span></div></div><div className="safety-bottom"><span className="status-dot green" />Synthetic data only <span className="safety-separator">·</span> Research prototype</div></article>
          </section>
          <footer className="page-footer"><span>© 2026 MedGuard AI</span><span><span className="status-dot green" /> {database === 'connected' ? 'Database connected' : `Database: ${database}`}</span><button onClick={() => setNotice('API reference: open /docs on the FastAPI server.')}>API reference <ArrowUpRight size={13} /></button></footer>
          </> : renderSection()}
        </main>
      </div>

      {patientModal && <div className="modal-backdrop" role="presentation" onMouseDown={(event) => { if (event.target === event.currentTarget) setPatientModal(false) }}><section className="patient-modal" role="dialog" aria-modal="true" aria-labelledby="patient-modal-title"><div className="modal-heading"><span className="modal-icon"><UserRound size={19} /></span><button className="icon-button modal-close" onClick={() => setPatientModal(false)} aria-label="Close dialog"><X size={18} /></button><div className="section-kicker">SYNTHETIC DATA ONLY</div><h2 id="patient-modal-title">Create patient record</h2><p>Add a fictional patient to exercise the current API.</p></div><form onSubmit={createPatient}><label htmlFor="patient-code">Record ID</label><input id="patient-code" required maxLength={40} placeholder="e.g. DEMO-1001" value={patientDraft.patient_code} onChange={(event) => setPatientDraft({ ...patientDraft, patient_code: event.target.value })} /><label htmlFor="patient-name">Display name</label><input id="patient-name" required maxLength={120} placeholder="e.g. Alex Morgan" value={patientDraft.display_name} onChange={(event) => setPatientDraft({ ...patientDraft, display_name: event.target.value })} /><label htmlFor="patient-dob">Date of birth <span>(optional)</span></label><input id="patient-dob" type="date" value={patientDraft.date_of_birth} onChange={(event) => setPatientDraft({ ...patientDraft, date_of_birth: event.target.value })} /><label htmlFor="patient-notes">Notes <span>(optional, synthetic only)</span></label><textarea id="patient-notes" rows={3} maxLength={2000} placeholder="Do not enter real patient information." value={patientDraft.notes} onChange={(event) => setPatientDraft({ ...patientDraft, notes: event.target.value })} />{patientError && <div className="form-error"><AlertTriangle size={15} />{patientError}</div>}<div className="modal-actions"><button type="button" className="button button-outline" onClick={() => setPatientModal(false)}>Cancel</button><button type="submit" className="button button-primary" disabled={patientSaving}>{patientSaving ? 'Saving…' : <><FilePlus2 size={16} /> Save record</>}</button></div></form></section></div>}
      {admissionModal && <div className="modal-backdrop" role="presentation" onMouseDown={(event) => { if (event.target === event.currentTarget) setAdmissionModal(false) }}><section className="patient-modal" role="dialog" aria-modal="true" aria-labelledby="admission-modal-title"><div className="modal-heading"><span className="modal-icon"><ClipboardList size={19} /></span><button className="icon-button modal-close" onClick={() => setAdmissionModal(false)} aria-label="Close dialog"><X size={18} /></button><div className="section-kicker">SYNTHETIC DATA ONLY</div><h2 id="admission-modal-title">Create admission</h2><p>Link a care episode to an active patient record.</p></div><form onSubmit={createAdmission}><label htmlFor="admission-patient">Patient</label><select className="modal-select" id="admission-patient" required value={admissionDraft.patient_id} onChange={(event) => setAdmissionDraft({ ...admissionDraft, patient_id: event.target.value })}><option value="">Select patient</option>{patients.map((patient) => <option key={patient.id} value={patient.id}>{patient.display_name} · {patient.patient_code}</option>)}</select><label htmlFor="admission-reference">Admission reference</label><input id="admission-reference" required minLength={2} maxLength={50} placeholder="e.g. ADM-DEMO-1001" value={admissionDraft.admission_reference} onChange={(event) => setAdmissionDraft({ ...admissionDraft, admission_reference: event.target.value })} /><label htmlFor="admission-department">Department <span>(optional)</span></label><input id="admission-department" maxLength={120} placeholder="e.g. Cardiology" value={admissionDraft.department} onChange={(event) => setAdmissionDraft({ ...admissionDraft, department: event.target.value })} /><label htmlFor="admission-date">Admission date <span>(optional)</span></label><input id="admission-date" type="date" value={admissionDraft.admission_date} onChange={(event) => setAdmissionDraft({ ...admissionDraft, admission_date: event.target.value })} />{admissionError && <div className="form-error"><AlertTriangle size={15} />{admissionError}</div>}<div className="modal-actions"><button type="button" className="button button-outline" onClick={() => setAdmissionModal(false)}>Cancel</button><button type="submit" className="button button-primary" disabled={admissionSaving}>{admissionSaving ? 'Saving…' : <><FilePlus2 size={16} /> Save admission</>}</button></div></form></section></div>}
      {notice && <div className="toast" role="status"><CheckCircle2 size={16} />{notice}<button onClick={() => setNotice('')} aria-label="Dismiss notification"><X size={14} /></button></div>}
    </div>
  )
}
