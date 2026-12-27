import { useEffect, useMemo, useRef, useState } from 'react'
import {
  Activity,
  AlertTriangle,
  Bell,
  CheckCircle2,
  ChevronDown,
  Cpu,
  Download,
  Eye,
  FileCheck2,
  History,
  Image as ImageIcon,
  Info,
  Layers3,
  LayoutDashboard,
  LockKeyhole,
  LogOut,
  Menu,
  RefreshCw,
  ScanLine,
  Search,
  Settings,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Trash2,
  UploadCloud,
  Video,
  X,
} from 'lucide-react'
import {
  Area,
  AreaChart,
  CartesianGrid,
  Cell,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import jsPDF from 'jspdf'
import './App.css'

const API = import.meta.env.VITE_API_URL || 'http://localhost:8000'

function resolveMediaUrl(url) {
  if (!url) return null
  if (
    url.startsWith('http://') ||
    url.startsWith('https://') ||
    url.startsWith('blob:') ||
    url.startsWith('data:')
  ) {
    return url
  }
  return `${API}${url.startsWith('/') ? '' : '/'}${url}`
}

function formatBytes(bytes) {
  if (!bytes && bytes !== 0) return ''
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`
}

function isVideoRecord(item, localFile) {
  if (item?.media_type === 'video') return true
  if (item?.frame_analysis?.length > 0) return true
  if (localFile?.type?.startsWith('video')) return true
  return Boolean(item?.filename?.toLowerCase().match(/\.(mp4|mov|avi)$/))
}

function buildChartData(history) {
  if (!Array.isArray(history) || history.length === 0) return []
  const byDay = new Map()

  for (const item of history) {
    if (!item?.uploaded_at) continue
    const dt = new Date(item.uploaded_at)
    if (Number.isNaN(dt.getTime())) continue
    const isoDay = dt.toISOString().slice(0, 10)
    const label = dt.toLocaleDateString('en-US', { month: 'short', day: 'numeric' })

    if (!byDay.has(isoDay)) {
      byDay.set(isoDay, { isoDay, name: label, real: 0, fake: 0, inconclusive: 0, total: 0 })
    }
    const bucket = byDay.get(isoDay)
    bucket.total += 1
    if (item.result === 'REAL') bucket.real += 1
    else if (item.result === 'FAKE') bucket.fake += 1
    else bucket.inconclusive += 1
  }

  return Array.from(byDay.values()).sort((a, b) => a.isoDay.localeCompare(b.isoDay))
}

function App() {
  const [page, setPage] = useState('dashboard')
  const [sidebar, setSidebar] = useState(false)
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState(null)
  const [analyzing, setAnalyzing] = useState(false)
  const [result, setResult] = useState(null)
  const [history, setHistory] = useState([])
  const [stats, setStats] = useState({
    total: 0,
    real: 0,
    fake: 0,
    inconclusive: 0,
    accuracy: null,
    model_mode: 'demo',
  })
  const [health, setHealth] = useState(null)
  const [apiOnline, setApiOnline] = useState(true)
  const [error, setError] = useState('')
  const [searchQuery, setSearchQuery] = useState('')
  const [verdictFilter, setVerdictFilter] = useState('ALL')
  const [loginOpen, setLoginOpen] = useState(false)
  const [auth, setAuth] = useState(null)
  const [inspectedRecord, setInspectedRecord] = useState(null)
  const [inspectLoading, setInspectLoading] = useState(false)
  const [reanalyzingId, setReanalyzingId] = useState(null)
  const inputRef = useRef(null)

  const loadData = async () => {
    try {
      const [hRes, sRes, healthRes] = await Promise.all([
        fetch(`${API}/api/history`),
        fetch(`${API}/api/stats`),
        fetch(`${API}/api/health`),
      ])
      if (hRes.ok) setHistory(await hRes.json())
      if (sRes.ok) setStats(await sRes.json())
      if (healthRes.ok) setHealth(await healthRes.json())
      setApiOnline(true)
    } catch {
      setApiOnline(false)
    }
  }

  useEffect(() => {
    let active = true
    Promise.all([
      fetch(`${API}/api/history`).then((r) => (r.ok ? r.json() : null)),
      fetch(`${API}/api/stats`).then((r) => (r.ok ? r.json() : null)),
      fetch(`${API}/api/health`).then((r) => (r.ok ? r.json() : null)),
    ])
      .then(([hData, sData, healthData]) => {
        if (!active) return
        if (hData) setHistory(hData)
        if (sData) setStats(sData)
        if (healthData) setHealth(healthData)
        setApiOnline(true)
      })
      .catch(() => {
        if (active) setApiOnline(false)
      })
    return () => {
      active = false
    }
  }, [])

  useEffect(() => {
    return () => {
      if (preview && preview.startsWith('blob:')) {
        URL.revokeObjectURL(preview)
      }
    }
  }, [preview])

  const selectFile = (chosen) => {
    setError('')
    if (!chosen) return
    const ok = ['image/jpeg', 'image/png', 'video/mp4', 'video/quicktime', 'video/x-msvideo']
    const extOk = /\.(jpe?g|png|mp4|mov|avi)$/i.test(chosen.name || '')
    if (!ok.includes(chosen.type) && !extOk) {
      setError('Unsupported file. Please upload JPG, PNG, MP4, MOV or AVI.')
      return
    }
    if (chosen.size > 100 * 1024 * 1024) {
      setError('File exceeds the 100 MB upload limit.')
      return
    }
    setFile(chosen)
    setResult(null)
    setPreview(URL.createObjectURL(chosen))
  }

  const clearSelectedFile = () => {
    setFile(null)
    setPreview(null)
    setResult(null)
    setError('')
    if (inputRef.current) inputRef.current.value = ''
  }

  const analyze = async () => {
    if (!file) {
      setError('Choose an image or video first.')
      return
    }
    setAnalyzing(true)
    setError('')
    const data = new FormData()
    data.append('file', file)
    try {
      const res = await fetch(`${API}/api/analyze`, { method: 'POST', body: data })
      const payload = await res.json()
      if (!res.ok) throw new Error(payload.detail || 'Analysis failed')
      setResult(payload)
      await loadData()
    } catch (e) {
      setError(`${e.message}. Make sure the backend API is running on ${API}.`)
    } finally {
      setAnalyzing(false)
    }
  }

  const inspectHistoryRecord = async (recordId) => {
    setInspectLoading(true)
    try {
      const res = await fetch(`${API}/api/history/${recordId}`)
      if (!res.ok) throw new Error('Unable to load record details')
      const detail = await res.json()
      setInspectedRecord(detail)
    } catch (e) {
      setError(e.message)
    } finally {
      setInspectLoading(false)
    }
  }

  const downloadReport = async (item = result) => {
    if (!item) return
    let fullItem = item
    if (item.id && !item.explanation) {
      try {
        const res = await fetch(`${API}/api/history/${item.id}`)
        if (res.ok) fullItem = await res.json()
      } catch {
        // Proceed with summary fields if detail fetch fails
      }
    }

    const pdf = new jsPDF()
    pdf.setFillColor(10, 12, 22)
    pdf.rect(0, 0, 210, 297, 'F')
    pdf.setTextColor(255)
    pdf.setFontSize(20)
    pdf.text('DeepGuard AI — Forensic Detection Report', 15, 22)
    pdf.setFontSize(10)
    pdf.setTextColor(150, 160, 190)
    pdf.text(`Generated: ${new Date().toLocaleString()}`, 15, 30)

    pdf.setFontSize(11)
    pdf.setTextColor(215, 220, 240)
    pdf.text(`File: ${fullItem.filename || file?.name || 'Unknown'}`, 15, 44)
    pdf.text(`Media Type: ${(fullItem.media_type || 'image').toUpperCase()}`, 15, 53)
    pdf.text(`Prediction: ${fullItem.result}`, 15, 62)
    pdf.text(
      `Confidence: ${fullItem.confidence == null ? 'Unavailable' : `${fullItem.confidence}%`}`,
      15,
      71,
    )
    pdf.text(`Engine Mode: ${fullItem.mode || 'DEMO — trained model not loaded'}`, 15, 80)

    let y = 95
    pdf.setTextColor(135, 125, 255)
    pdf.text('AI Forensic Explanation:', 15, y)
    y += 8
    pdf.setTextColor(240, 242, 250)
    const expLines = pdf.splitTextToSize(
      fullItem.explanation || 'No explanation available.',
      180,
    )
    pdf.text(expLines, 15, y)
    y += expLines.length * 6 + 10

    if (fullItem.model_breakdown && y < 235) {
      const mb = fullItem.model_breakdown
      pdf.setTextColor(135, 125, 255)
      pdf.text('Multi-Model Forensic Breakdown:', 15, y)
      y += 7
      pdf.setTextColor(220, 225, 240)
      pdf.text(`• Pipeline: ${mb.pipeline_scope || 'Standard'}`, 18, y)
      y += 6
      pdf.text(`• General AI Detector: ${mb.general_ai_score}% synthetic likelihood`, 18, y)
      y += 6
      pdf.text(
        `• Face Deepfake Detector: ${mb.face_deepfake_score == null ? 'No face detected' : `${mb.face_deepfake_score}%`}`,
        18,
        y,
      )
      y += 6
      pdf.text(`• Metadata Signal: ${mb.metadata_signal}`, 18, y)
      y += 6
      pdf.text(`• Texture / FFT Score: ${mb.texture_score}/100`, 18, y)
      y += 9
    }

    if (fullItem.regions?.length > 0 && y < 250) {
      pdf.setTextColor(135, 125, 255)
      pdf.text('Regional Attribution Scores:', 15, y)
      y += 8
      pdf.setTextColor(220, 225, 240)
      for (const r of fullItem.regions) {
        pdf.text(`• ${r.name}: ${r.score}%`, 18, y)
        y += 7
      }
    }

    pdf.save(`DeepGuard-${fullItem.filename || 'report'}.pdf`)
  }

  const deleteHistory = async (id) => {
    await fetch(`${API}/api/history/${id}`, { method: 'DELETE' })
    if (inspectedRecord?.id === id) setInspectedRecord(null)
    await loadData()
  }

  const reanalyzeHistoryRecord = async (recordId) => {
    setReanalyzingId(recordId)
    setError('')
    try {
      const res = await fetch(`${API}/api/history/${recordId}/reanalyze`, { method: 'POST' })
      const payload = await res.json()
      if (!res.ok) throw new Error(payload.detail || 'Re-analysis failed')
      setInspectedRecord(payload)
      await loadData()
    } catch (e) {
      setError(`${e.message}. Make sure the updated backend API is running on ${API}.`)
    } finally {
      setReanalyzingId(null)
    }
  }

  const chartData = useMemo(() => buildChartData(history), [history])

  const filteredHistory = useMemo(() => {
    const q = searchQuery.trim().toLowerCase()
    return history.filter((item) => {
      const matchesQuery =
        !q ||
        item.filename?.toLowerCase().includes(q) ||
        item.result?.toLowerCase().includes(q) ||
        item.mode?.toLowerCase().includes(q)
      const matchesVerdict = verdictFilter === 'ALL' || item.result === verdictFilter
      return matchesQuery && matchesVerdict
    })
  }, [history, searchQuery, verdictFilter])

  const nav = [
    ['dashboard', 'Dashboard', LayoutDashboard],
    ['detect', 'Media Analysis', ScanLine],
    ['history', 'Detection History', History],
    ['about', 'Platform & Docs', Info],
  ]

  const isLiveModel = health?.model_mode === 'live'

  return (
    <div className="app-shell">
      <aside className={`sidebar ${sidebar ? 'open' : ''}`}>
        <div className="brand">
          <div className="brand-mark">
            <ShieldCheck size={22} />
          </div>
          <div>
            <b>DeepGuard</b>
            <span>FORENSIC SAAS</span>
          </div>
          <span className="plan-pill">PRO</span>
        </div>

        <nav>
          {nav.map(([id, label, Icon]) => (
            <button
              key={id}
              onClick={() => {
                setPage(id)
                setSidebar(false)
              }}
              className={page === id ? 'active' : ''}
            >
              <Icon size={18} />
              <span>{label}</span>
              {id === 'detect' && <small>XAI</small>}
            </button>
          ))}
        </nav>

        <div className="side-bottom">
          <button
            onClick={() => {
              setPage('about')
              setSidebar(false)
            }}
          >
            <Settings size={18} />
            <span>Workspace Info</span>
          </button>

          <div className="status-card">
            <div className="status-row">
              <span className={`online-dot ${apiOnline ? (isLiveModel ? 'live' : 'warn') : 'off'}`} />
              <span>{apiOnline ? (isLiveModel ? 'Live AI Engine' : 'Fallback Mode') : 'API Offline'}</span>
            </div>
            <b>{apiOnline ? health?.model_name || 'Demo Detector' : 'Connect Port 8000'}</b>
          </div>
        </div>
      </aside>

      {sidebar && (
        <button className="overlay" aria-label="Close menu" onClick={() => setSidebar(false)} />
      )}

      <main className="main">
        <header className="topbar">
          <div className="topbar-left">
            <button className="menu-btn" onClick={() => setSidebar(true)} aria-label="Open menu">
              <Menu size={20} />
            </button>
            <div className="search">
              <Search size={16} />
              <input
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="Search filenames, verdicts, models..."
              />
              {searchQuery && (
                <button
                  type="button"
                  className="search-clear"
                  onClick={() => setSearchQuery('')}
                  aria-label="Clear search"
                >
                  <X size={14} />
                </button>
              )}
            </div>
          </div>

          <div className="top-actions">
            <div className={`engine-chip ${isLiveModel ? 'live' : 'demo'}`}>
              <Sparkles size={13} />
              <span>{isLiveModel ? 'ViT + Grad-CAM Live' : 'Demo Mode'}</span>
            </div>
            <button
              className="icon-btn"
              onClick={loadData}
              title="Refresh telemetry"
              aria-label="Refresh telemetry"
            >
              <RefreshCw size={16} />
            </button>
            <button className="icon-btn" title="Notifications" aria-label="Notifications">
              <Bell size={16} />
              <i />
            </button>
            <button className="profile" onClick={() => setLoginOpen(true)}>
              <div className="avatar">{auth?.name?.[0] || 'A'}</div>
              <div>
                <b>{auth?.name || 'Alex Morgan'}</b>
                <span>{auth ? 'Signed In · Analyst' : 'Security Workspace'}</span>
              </div>
              <ChevronDown size={15} />
            </button>
          </div>
        </header>

        <div className="content">
          {page === 'dashboard' && (
            <Dashboard
              stats={stats}
              chartData={chartData}
              history={filteredHistory}
              setPage={setPage}
              onInspect={inspectHistoryRecord}
              health={health}
            />
          )}
          {page === 'detect' && (
            <Detect
              file={file}
              preview={preview}
              selectFile={selectFile}
              clearFile={clearSelectedFile}
              analyze={analyze}
              analyzing={analyzing}
              result={result}
              error={error}
              inputRef={inputRef}
              downloadReport={downloadReport}
              health={health}
            />
          )}
          {page === 'history' && (
            <HistoryPage
              history={filteredHistory}
              totalCount={history.length}
              verdictFilter={verdictFilter}
              setVerdictFilter={setVerdictFilter}
              deleteHistory={deleteHistory}
              downloadReport={downloadReport}
              onInspect={inspectHistoryRecord}
              onReanalyze={reanalyzeHistoryRecord}
              reanalyzingId={reanalyzingId}
            />
          )}
          {page === 'about' && <About health={health} stats={stats} />}
        </div>
      </main>

      {loginOpen && (
        <LoginModal
          close={() => setLoginOpen(false)}
          auth={auth}
          setAuth={(u) => {
            setAuth(u)
            setLoginOpen(false)
          }}
        />
      )}

      {(inspectedRecord || inspectLoading) && (
        <InspectionModal
          record={inspectedRecord}
          loading={inspectLoading}
          onClose={() => setInspectedRecord(null)}
          onDownload={downloadReport}
          onReanalyze={reanalyzeHistoryRecord}
          reanalyzing={Boolean(inspectedRecord && reanalyzingId === inspectedRecord.id)}
        />
      )}
    </div>
  )
}

function PageTitle({ eyebrow, title, subtitle, action }) {
  return (
    <div className="page-title">
      <div>
        <span>{eyebrow}</span>
        <h1>{title}</h1>
        {subtitle && <p className="page-subtitle">{subtitle}</p>}
      </div>
      {action}
    </div>
  )
}

function Dashboard({ stats, chartData, history, setPage, onInspect, health }) {
  const total = stats.total || 0
  const realCount = stats.real || 0
  const fakeCount = stats.fake || 0
  const inconclusiveCount = stats.inconclusive ?? Math.max(0, total - realCount - fakeCount)

  const imageCount = history.filter((r) => !isVideoRecord(r)).length
  const videoCount = history.filter((r) => isVideoRecord(r)).length

  const realPct = total > 0 ? `${Math.round((realCount / total) * 100)}%` : '0%'
  const fakePct = total > 0 ? `${Math.round((fakeCount / total) * 100)}%` : '0%'

  const cards = [
    [
      'Total Analyzed',
      total,
      `${imageCount} images · ${videoCount} videos`,
      'purple',
      Layers3,
    ],
    ['Authentic (Real)', realCount, `${realPct} of analyzed media`, 'green', ShieldCheck],
    ['Manipulated (Fake)', fakeCount, `${fakePct} flagged synthetic`, 'pink', ShieldAlert],
    [
      'Avg. Confidence',
      stats.accuracy == null ? 'N/A' : `${stats.accuracy}%`,
      health?.model_mode === 'live' ? 'Live ViT inference' : 'Awaiting live scans',
      'blue',
      Activity,
    ],
  ]

  const pie = [
    { name: 'Real', value: realCount, color: '#34d399' },
    { name: 'Fake', value: fakeCount, color: '#ec4899' },
    ...(inconclusiveCount > 0
      ? [{ name: 'Inconclusive', value: inconclusiveCount, color: '#7768ff' }]
      : []),
  ].filter((d) => d.value > 0)

  const displayPie =
    pie.length > 0 ? pie : [{ name: 'No Data', value: 1, color: '#24263b' }]

  return (
    <>
      <PageTitle
        eyebrow="WORKSPACE TELEMETRY"
        title="Detection Dashboard"
        subtitle="Real-time authenticity metrics, temporal trends, and explainable AI history."
        action={
          <button className="primary" onClick={() => setPage('detect')}>
            <ScanLine size={17} /> New Analysis
          </button>
        }
      />

      <div className="metric-grid">
        {cards.map(([label, value, note, color, Icon]) => (
          <div className="metric-card" key={label}>
            <div className={`metric-icon ${color}`}>
              <Icon size={21} />
            </div>
            <div>
              <span>{label}</span>
              <strong>{value}</strong>
              <small className="metric-note">{note}</small>
            </div>
          </div>
        ))}
      </div>

      <div className="charts-grid">
        <section className="panel chart-panel">
          <div className="panel-head">
            <div>
              <b>Detection Analytics</b>
              <span>Daily media volume grouped from detection history</span>
            </div>
            <span className="pill-tag">{chartData.length} active days</span>
          </div>

          {chartData.length > 0 ? (
            <ResponsiveContainer width="100%" height={250}>
              <AreaChart data={chartData} margin={{ top: 18, right: 8, left: -22, bottom: 0 }}>
                <defs>
                  <linearGradient id="realGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#34d399" stopOpacity={0.36} />
                    <stop offset="95%" stopColor="#34d399" stopOpacity={0} />
                  </linearGradient>
                  <linearGradient id="fakeGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#ec4899" stopOpacity={0.3} />
                    <stop offset="95%" stopColor="#ec4899" stopOpacity={0} />
                  </linearGradient>
                  <linearGradient id="totalGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#7b6bff" stopOpacity={0.28} />
                    <stop offset="95%" stopColor="#7b6bff" stopOpacity={0} />
                  </linearGradient>
                </defs>
                <CartesianGrid stroke="rgba(148,163,184,0.08)" vertical={false} />
                <XAxis dataKey="name" stroke="#7d839e" fontSize={11} tickLine={false} axisLine={false} />
                <YAxis
                  stroke="#7d839e"
                  fontSize={11}
                  allowDecimals={false}
                  tickLine={false}
                  axisLine={false}
                />
                <Tooltip
                  contentStyle={{
                    background: '#121424',
                    border: '1px solid rgba(129,116,245,0.35)',
                    borderRadius: '10px',
                    fontSize: '12px',
                  }}
                />
                <Area
                  type="monotone"
                  dataKey="total"
                  name="Total"
                  stroke="#8b7dff"
                  strokeWidth={2}
                  fill="url(#totalGrad)"
                />
                <Area
                  type="monotone"
                  dataKey="real"
                  name="Real"
                  stroke="#34d399"
                  strokeWidth={2}
                  fill="url(#realGrad)"
                />
                <Area
                  type="monotone"
                  dataKey="fake"
                  name="Fake"
                  stroke="#ec4899"
                  strokeWidth={2}
                  fill="url(#fakeGrad)"
                />
              </AreaChart>
            </ResponsiveContainer>
          ) : (
            <div className="chart-empty">
              <Activity size={28} />
              <p>No detection history yet. Analyze an image or video to populate timeline analytics.</p>
            </div>
          )}
        </section>

        <section className="panel pie-panel">
          <div className="panel-head">
            <div>
              <b>Verdict Distribution</b>
              <span>Real vs Fake vs Inconclusive</span>
            </div>
          </div>
          <div className="pie-wrap">
            <ResponsiveContainer width="100%" height={200}>
              <PieChart>
                <Pie
                  data={displayPie}
                  innerRadius={58}
                  outerRadius={80}
                  paddingAngle={pie.length > 1 ? 4 : 0}
                  dataKey="value"
                  stroke="none"
                >
                  {displayPie.map((entry) => (
                    <Cell key={entry.name} fill={entry.color} />
                  ))}
                </Pie>
              </PieChart>
            </ResponsiveContainer>
            <div className="pie-center">
              <strong>{total}</strong>
              <span>Total</span>
            </div>
          </div>
          <div className="legend">
            <span>
              <i className="green-dot" />
              Real <b>{realCount}</b>
            </span>
            <span>
              <i className="pink-dot" />
              Fake <b>{fakeCount}</b>
            </span>
            {inconclusiveCount > 0 && (
              <span>
                <i className="purple-dot" />
                Demo <b>{inconclusiveCount}</b>
              </span>
            )}
          </div>
        </section>
      </div>

      <section className="panel recent">
        <div className="panel-head">
          <div>
            <b>Recent Detection History</b>
            <span>Latest verified and archived media scans</span>
          </div>
          <button onClick={() => setPage('history')}>
            View all <ChevronDown size={14} style={{ transform: 'rotate(-90deg)' }} />
          </button>
        </div>
        <RecentTable history={history.slice(0, 5)} compact onInspect={onInspect} />
      </section>
    </>
  )
}

function Detect({
  file,
  preview,
  selectFile,
  clearFile,
  analyze,
  analyzing,
  result,
  error,
  inputRef,
  downloadReport,
  health,
}) {
  const [showHeatmap, setShowHeatmap] = useState(true)
  const videoMode = isVideoRecord(result, file)
  const heatmapUrl = resolveMediaUrl(result?.heatmap)
  const isLive = health?.model_mode === 'live'

  return (
    <>
      <PageTitle
        eyebrow="EXPLAINABLE AI LAB"
        title="Analyze Media"
        subtitle="Upload an image or video for face-aware ViT detection and Grad-CAM attribution."
        action={
          <div className={`status-pill ${isLive ? 'live' : 'demo'}`}>
            <Cpu size={15} />
            <span>{isLive ? `Live · ${health?.model_name}` : 'Demo Fallback Mode'}</span>
          </div>
        }
      />

      <div className="detect-grid">
        <section className="panel upload-panel">
          <div className="panel-head">
            <div>
              <b>Upload Media</b>
              <span>Supports JPG, PNG, MP4, MOV, AVI (max 100 MB)</span>
            </div>
            {file && (
              <button type="button" onClick={clearFile}>
                <X size={13} /> Clear
              </button>
            )}
          </div>

          <div
            className={`dropzone ${preview ? 'filled' : ''}`}
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => {
              e.preventDefault()
              selectFile(e.dataTransfer.files[0])
            }}
            onClick={() => inputRef.current.click()}
          >
            <input
              ref={inputRef}
              type="file"
              accept=".jpg,.jpeg,.png,.mp4,.mov,.avi"
              hidden
              onChange={(e) => selectFile(e.target.files[0])}
            />
            {preview ? (
              file?.type?.startsWith('video') ? (
                <video src={preview} controls />
              ) : (
                <img src={preview} alt="Upload preview" />
              )
            ) : (
              <>
                <div className="upload-icon">
                  <UploadCloud size={30} />
                </div>
                <h3>Drop media here to inspect</h3>
                <p>
                  or <b>browse files</b> from your device
                </p>
                <small>Face crop + ViT inference + Grad-CAM saliency overlay</small>
              </>
            )}
          </div>

          {file && (
            <div className="file-meta-bar">
              <FileCheck2 size={15} />
              <span>{file.name}</span>
              <small>{formatBytes(file.size)}</small>
            </div>
          )}

          {error && (
            <div className="error">
              <AlertTriangle size={16} />
              <span>{error}</span>
            </div>
          )}

          <button className="analyze-btn" disabled={analyzing} onClick={analyze}>
            {analyzing ? (
              <>
                <span className="spinner" /> Running AI Inference & XAI...
              </>
            ) : (
              <>
                <ScanLine size={18} /> Analyze Media
              </>
            )}
          </button>
        </section>

        <section className="panel result-panel">
          <div className="panel-head">
            <div>
              <b>Forensic Analysis Result</b>
              <span>
                {!result
                  ? 'Awaiting media upload'
                  : result.result === 'INCONCLUSIVE'
                    ? 'Fallback response — model unavailable'
                    : result.mode}
              </span>
            </div>
            {result && (
              <button onClick={() => downloadReport(result)}>
                <Download size={14} /> Export PDF
              </button>
            )}
          </div>

          {!result ? (
            <div className="empty-result">
              <div>
                <Eye size={32} />
              </div>
              <h3>Ready for Explainable Analysis</h3>
              <p>
                Upload an image or video to receive authenticity confidence, XAI saliency heatmaps,
                and region-level attribution.
              </p>
            </div>
          ) : (
            <div className="result-content">
              <div className={`verdict ${result.result.toLowerCase()}`}>
                <div className="verdict-icon">
                  {result.result === 'REAL' ? (
                    <ShieldCheck />
                  ) : result.result === 'FAKE' ? (
                    <AlertTriangle />
                  ) : (
                    <Cpu />
                  )}
                </div>
                <div>
                  <span>DETECTION VERDICT</span>
                  <strong>{result.result}</strong>
                  <small className="verdict-sub">
                    {result.result === 'FAKE'
                      ? 'AI-Generated or Manipulated Media Detected'
                      : result.result === 'REAL'
                        ? 'Authentic / Natural Media Verified'
                        : 'Analysis Inconclusive'}
                  </small>
                </div>
                <div className="confidence">
                  <b>{result.confidence == null ? 'N/A' : `${result.confidence}%`}</b>
                  <span>{result.confidence == null ? 'Unavailable' : 'Confidence'}</span>
                </div>
              </div>

              {result.result === 'INCONCLUSIVE' ? (
                <>
                  <div className="demo-note">
                    <Cpu size={14} />
                    <span>
                      <b>Fallback Mode:</b> {result.mode}
                    </span>
                  </div>
                  <div className="demo-explanation">
                    <p>{result.explanation}</p>
                  </div>
                </>
              ) : (
                <>
                  <div className="explain-grid">
                    <div className="heatmap">
                      <div className="heatmap-head">
                        <b>Visual XAI Heatmap</b>
                        {heatmapUrl && preview && (
                          <button
                            type="button"
                            className="mini-toggle"
                            onClick={() => setShowHeatmap((s) => !s)}
                          >
                            {showHeatmap ? 'Original' : 'Heatmap'}
                          </button>
                        )}
                      </div>
                      {heatmapUrl || preview ? (
                        <img
                          src={showHeatmap && heatmapUrl ? heatmapUrl : resolveMediaUrl(result.preview_url) || preview}
                          alt="Explainability saliency map"
                        />
                      ) : (
                        <div className="heatmap-placeholder">No preview available</div>
                      )}
                      <span>
                        {heatmapUrl && showHeatmap
                          ? 'Grad-CAM / gradient saliency overlay (JET)'
                          : 'Analyzed media frame'}
                      </span>
                    </div>

                    <div className="reason">
                      <b>Prediction Reasoning</b>
                      <p>{result.explanation}</p>
                      {result.model_breakdown && (
                        <ModelBreakdown breakdown={result.model_breakdown} />
                      )}
                      {result.regions?.length > 0 && (
                        <div className="regions-list">
                          {result.regions.map((r) => (
                            <div className="region" key={r.name}>
                              <span>{r.name}</span>
                              <div>
                                <i style={{ width: `${Math.min(100, Math.max(0, r.score))}%` }} />
                              </div>
                              <b>{r.score}%</b>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  </div>

                  {videoMode && result.frame_analysis?.length > 0 && (
                    <div className="frames">
                      <b>Frame-by-Frame Temporal Analysis ({result.frame_analysis.length} frames)</b>
                      <div className="frames-grid">
                        {result.frame_analysis.map((f) => (
                          <div key={`${f.frame_index}-${f.timestamp}`} className="frame-card">
                            <span>
                              #{f.frame_index} · {f.timestamp}
                            </span>
                            <strong className={f.result === 'REAL' ? 'real' : 'review'}>
                              {f.result}
                            </strong>
                            <small>{f.confidence}%</small>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </>
              )}
            </div>
          )}
        </section>
      </div>
    </>
  )
}

function RecentTable({ history, compact = false, onInspect }) {
  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            <th>File Name</th>
            <th>Upload Date</th>
            <th>Result</th>
            <th>Confidence</th>
            <th>Action</th>
          </tr>
        </thead>
        <tbody>
          {history.length ? (
            history.map((r) => (
              <tr key={r.id}>
                <td>
                  <div className="file-cell">
                    <span>
                      {isVideoRecord(r) ? <Video size={16} /> : <ImageIcon size={16} />}
                    </span>
                    <b>{r.filename}</b>
                  </div>
                </td>
                <td>{new Date(r.uploaded_at).toLocaleDateString()}</td>
                <td>
                  <span className={`result-badge ${r.result?.toLowerCase()}`}>
                    {r.result === 'REAL' ? (
                      <CheckCircle2 size={13} />
                    ) : r.result === 'FAKE' ? (
                      <AlertTriangle size={13} />
                    ) : (
                      <Cpu size={13} />
                    )}{' '}
                    {r.result}
                  </span>
                </td>
                <td>
                  <b>{r.confidence == null ? 'N/A' : `${r.confidence}%`}</b>
                </td>
                <td>
                  <button className="row-btn" onClick={() => onInspect(r.id)}>
                    <Eye size={15} />
                    {compact ? 'Inspect' : 'View Report'}
                  </button>
                </td>
              </tr>
            ))
          ) : (
            <tr>
              <td colSpan="5" className="empty-table">
                No detection records match the current filter.
              </td>
            </tr>
          )}
        </tbody>
      </table>
    </div>
  )
}

function HistoryPage({
  history,
  totalCount,
  verdictFilter,
  setVerdictFilter,
  deleteHistory,
  downloadReport,
  onInspect,
  onReanalyze,
  reanalyzingId,
}) {
  const filters = ['ALL', 'REAL', 'FAKE', 'INCONCLUSIVE']

  return (
    <>
      <PageTitle
        eyebrow="AUDIT ARCHIVE"
        title="Detection History"
        subtitle="Inspect past scans, review XAI heatmaps, or export compliance PDF reports."
      />
      <section className="panel history-table">
        <div className="panel-head">
          <div>
            <b>All Analyses</b>
            <span>
              Showing {history.length} of {totalCount} records
            </span>
          </div>
          <div className="filter-pills">
            {filters.map((f) => (
              <button
                key={f}
                className={verdictFilter === f ? 'active' : ''}
                onClick={() => setVerdictFilter(f)}
              >
                {f}
              </button>
            ))}
          </div>
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>File Name</th>
                <th>Uploaded</th>
                <th>Result</th>
                <th>Confidence</th>
                <th>Engine</th>
                <th>Actions</th>
              </tr>
            </thead>
            <tbody>
              {history.length ? (
                history.map((r) => (
                  <tr key={r.id}>
                    <td>
                      <div className="file-cell">
                        <span>
                          {isVideoRecord(r) ? <Video size={16} /> : <ImageIcon size={16} />}
                        </span>
                        <b>{r.filename}</b>
                      </div>
                    </td>
                    <td>{new Date(r.uploaded_at).toLocaleString()}</td>
                    <td>
                      <span className={`result-badge ${r.result?.toLowerCase()}`}>{r.result}</span>
                    </td>
                    <td>
                      <b>{r.confidence == null ? 'N/A' : `${r.confidence}%`}</b>
                    </td>
                    <td className="mode-cell">{r.mode || 'Demo'}</td>
                    <td>
                      <div className="table-actions">
                        <button title="Inspect XAI details" onClick={() => onInspect(r.id)}>
                          <Eye size={15} />
                        </button>
                        <button
                          title="Re-run with multi-model ensemble"
                          disabled={reanalyzingId === r.id}
                          onClick={() => onReanalyze(r.id)}
                        >
                          <RefreshCw size={15} className={reanalyzingId === r.id ? 'spin-icon' : ''} />
                        </button>
                        <button title="Download PDF report" onClick={() => downloadReport(r)}>
                          <Download size={15} />
                        </button>
                        <button
                          className="delete"
                          title="Delete record"
                          onClick={() => deleteHistory(r.id)}
                        >
                          <Trash2 size={15} />
                        </button>
                      </div>
                    </td>
                  </tr>
                ))
              ) : (
                <tr>
                  <td colSpan="6" className="empty-table">
                    No detection records found.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </section>
    </>
  )
}

function About({ health, stats }) {
  return (
    <>
      <PageTitle
        eyebrow="PLATFORM ARCHITECTURE"
        title="About DeepGuard AI"
        subtitle="Production-ready deepfake forensics powered by Vision Transformers and Explainable AI."
      />
      <div className="about-grid">
        <section className="panel about-main">
          <div className="about-hero">
            <div className="hero-logo">
              <ShieldCheck size={32} />
            </div>
            <div>
              <span>EXPLAINABLE DEEPFAKE DETECTION SAAS</span>
              <h2>Defending digital trust through transparent intelligence.</h2>
            </div>
          </div>
          <p>
            DeepGuard AI combines OpenCV Haar-Cascade facial localization, a pretrained Hugging Face
            Vision Transformer deepfake detector, and gradient-based Grad-CAM / saliency attribution
            to provide verifiable predictions across images and multi-frame videos.
          </p>
          <div className="tech-grid">
            <div>
              <Cpu />
              <b>Transformer Vision</b>
              <span>
                {health?.model_name
                  ? `Active model: ${health.model_name} running on ${(health.device || 'cpu').toUpperCase()}.`
                  : 'Pretrained ViT classification pipeline with automatic fallback protection.'}
              </span>
            </div>
            <div>
              <Eye />
              <b>Explainable AI</b>
              <span>
                Grad-CAM & gradient saliency overlays highlight facial regions driving each verdict.
              </span>
            </div>
            <div>
              <LockKeyhole />
              <b>Forensic Audit Trail</b>
              <span>
                {stats.total || 0} persisted records with downloadable PDF reports and clean media lifecycle.
              </span>
            </div>
          </div>
        </section>

        <aside className="panel stack">
          <b>Technology Stack</b>
          {[
            'React 19 + Poppins UI',
            'FastAPI + Uvicorn API',
            'PyTorch + Transformers ViT',
            'OpenCV Haar Face Crop',
            'Grad-CAM + JET Saliency',
            'SQLite + Recharts + jsPDF',
          ].map((x, i) => (
            <div key={x}>
              <span>0{i + 1}</span>
              {x}
              <CheckCircle2 size={15} />
            </div>
          ))}
        </aside>
      </div>
    </>
  )
}

function ModelBreakdown({ breakdown }) {
  if (!breakdown) return null
  const hasAiMeta = breakdown.metadata_ai_tags?.length > 0

  return (
    <div className="breakdown-box">
      <div className="breakdown-head">
        <span>FORENSIC MODEL BREAKDOWN</span>
        <small className={breakdown.face_detected ? 'scope-face' : 'scope-gen'}>
          {breakdown.pipeline_scope}
        </small>
      </div>
      <div className="breakdown-grid">
        <div className="breakdown-item">
          <span>General AI Detector</span>
          <b>{breakdown.general_ai_score}%</b>
          <small>Full-frame synthetic score</small>
        </div>
        <div className="breakdown-item">
          <span>Face Deepfake Detector</span>
          <b>
            {breakdown.face_deepfake_score == null
              ? 'N/A'
              : `${breakdown.face_deepfake_score}%`}
          </b>
          <small>
            {breakdown.face_detected ? 'Strict Haar face crop' : 'No frontal face found'}
          </small>
        </div>
        <div className="breakdown-item">
          <span>Texture / FFT Anomaly</span>
          <b>{breakdown.texture_score}/100</b>
          <small>
            Laplacian {breakdown.laplacian_var} · FFT {breakdown.fft_hf_ratio}
          </small>
        </div>
        <div className={`breakdown-item ${hasAiMeta ? 'meta-alert' : ''}`}>
          <span>Metadata & Provenance</span>
          <b>{hasAiMeta ? 'AI Flagged' : 'Neutral'}</b>
          <small>{breakdown.metadata_signal}</small>
        </div>
      </div>
    </div>
  )
}

function InspectionModal({ record, loading, onClose, onDownload, onReanalyze, reanalyzing }) {
  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="inspect-modal" onClick={(e) => e.stopPropagation()}>
        <button type="button" className="modal-close" onClick={onClose} aria-label="Close">
          <X size={18} />
        </button>

        {loading || !record ? (
          <div className="inspect-loading">
            <span className="spinner" /> Loading forensic record...
          </div>
        ) : (
          <>
            <div className="inspect-head">
              <div>
                <span>FORENSIC RECORD · {record.media_type?.toUpperCase()}</span>
                <h2>{record.filename}</h2>
                <small>{new Date(record.uploaded_at).toLocaleString()} · {record.mode}</small>
              </div>
              <div className="inspect-actions">
                <button
                  className="secondary"
                  disabled={reanalyzing}
                  onClick={() => onReanalyze(record.id)}
                >
                  <RefreshCw size={14} className={reanalyzing ? 'spin-icon' : ''} />{' '}
                  {reanalyzing ? 'Re-analyzing...' : 'Re-analyze'}
                </button>
                <button className="primary" onClick={() => onDownload(record)}>
                  <Download size={15} /> Export PDF
                </button>
              </div>
            </div>

            <div className={`verdict ${record.result?.toLowerCase()}`}>
              <div className="verdict-icon">
                {record.result === 'REAL' ? (
                  <ShieldCheck />
                ) : record.result === 'FAKE' ? (
                  <AlertTriangle />
                ) : (
                  <Cpu />
                )}
              </div>
              <div>
                <span>VERDICT</span>
                <strong>{record.result}</strong>
                <small className="verdict-sub">
                  {record.result === 'FAKE'
                    ? 'AI-Generated or Manipulated Media Detected'
                    : record.result === 'REAL'
                      ? 'Authentic / Natural Media Verified'
                      : 'Analysis Inconclusive'}
                </small>
              </div>
              <div className="confidence">
                <b>{record.confidence == null ? 'N/A' : `${record.confidence}%`}</b>
                <span>{record.confidence == null ? 'Unavailable' : 'Confidence'}</span>
              </div>
            </div>

            <div className="inspect-media-grid">
              <div className="inspect-box">
                <b>Original Media</b>
                {isVideoRecord(record) ? (
                  <video src={resolveMediaUrl(record.preview_url)} controls />
                ) : (
                  <img src={resolveMediaUrl(record.preview_url)} alt={record.filename} />
                )}
              </div>
              <div className="inspect-box">
                <b>XAI Saliency Heatmap</b>
                {record.heatmap ? (
                  <img src={resolveMediaUrl(record.heatmap)} alt="XAI Heatmap" />
                ) : (
                  <div className="heatmap-placeholder">
                    No heatmap stored for this record (demo scan).
                  </div>
                )}
              </div>
            </div>

            <div className="demo-explanation">
              <p>{record.explanation}</p>
            </div>

            {record.model_breakdown && (
              <div className="inspect-breakdown">
                <ModelBreakdown breakdown={record.model_breakdown} />
              </div>
            )}

            {record.regions?.length > 0 && (
              <div className="inspect-regions">
                <b>Regional Attribution Scores</b>
                {record.regions.map((r) => (
                  <div className="region" key={r.name}>
                    <span>{r.name}</span>
                    <div>
                      <i style={{ width: `${Math.min(100, Math.max(0, r.score))}%` }} />
                    </div>
                    <b>{r.score}%</b>
                  </div>
                ))}
              </div>
            )}

            {record.frame_analysis?.length > 0 && (
              <div className="frames">
                <b>Frame-by-Frame Analysis ({record.frame_analysis.length} frames)</b>
                <div className="frames-grid">
                  {record.frame_analysis.map((f) => (
                    <div key={`${f.frame_index}-${f.timestamp}`} className="frame-card">
                      <span>
                        #{f.frame_index} · {f.timestamp}
                      </span>
                      <strong className={f.result === 'REAL' ? 'real' : 'review'}>{f.result}</strong>
                      <small>{f.confidence}%</small>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </>
        )}
      </div>
    </div>
  )
}

function LoginModal({ close, auth, setAuth }) {
  const [email, setEmail] = useState(auth?.email || '')
  const [password, setPassword] = useState('')
  const [error, setError] = useState('')

  const submit = async (e) => {
    e.preventDefault()
    setError('')
    try {
      const r = await fetch(`${API}/api/auth/login`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ email, password }),
      })
      const d = await r.json()
      if (!r.ok) throw new Error(d.detail)
      setAuth(d.user)
    } catch (err) {
      setError(err.message)
    }
  }

  return (
    <div className="modal-backdrop">
      <form className="login-modal" onSubmit={submit}>
        <button type="button" className="modal-close" onClick={close}>
          <X size={18} />
        </button>
        <div className="brand-mark">
          <ShieldCheck size={24} />
        </div>
        <h2>{auth ? 'Workspace Session' : 'Sign in to DeepGuard'}</h2>
        <p>Access your forensic detection workspace and audit reports.</p>
        <label>
          Work Email
          <input
            type="email"
            required
            value={email}
            onChange={(e) => setEmail(e.target.value)}
            placeholder="analyst@company.com"
          />
        </label>
        <label>
          Password
          <input
            type="password"
            required
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            placeholder="••••••••"
          />
        </label>
        {error && <div className="error">{error}</div>}
        <button className="analyze-btn" type="submit">
          <LogOut size={17} /> {auth ? 'Switch Account' : 'Sign In'}
        </button>
        {auth && (
          <button
            type="button"
            className="signout-btn"
            onClick={() => setAuth(null)}
          >
            Sign Out
          </button>
        )}
      </form>
    </div>
  )
}

export default App
