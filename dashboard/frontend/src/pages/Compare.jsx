import { useEffect, useState, useRef } from 'react'
import { CheckCircle, XCircle, ChevronDown, ChevronUp, ArrowRight } from 'lucide-react'

// ── Flip badge ────────────────────────────────────────────────────────
const FLIP_META = {
  'fail→pass': { label: 'Improved', cls: 'bg-green-900 text-green-300 border-green-700' },
  'pass→fail': { label: 'Regressed', cls: 'bg-red-900 text-red-300 border-red-700' },
  'same_pass': { label: 'Still passing', cls: 'bg-gray-800 text-gray-400 border-gray-700' },
  'same_fail': { label: 'Still failing', cls: 'bg-gray-800 text-gray-400 border-gray-700' },
}
const DIFF_COLOR = { easy: 'text-green-400', medium: 'text-yellow-400', hard: 'text-orange-400', extreme: 'text-red-400' }

function FlipBadge({ flip }) {
  const m = FLIP_META[flip] ?? FLIP_META['same_fail']
  return (
    <span className={`text-xs font-semibold px-2 py-0.5 rounded border ${m.cls}`}>{m.label}</span>
  )
}

// ── Message bubble ────────────────────────────────────────────────────
const MSG_STYLE = {
  system:    'text-gray-600 text-xs italic',
  user:      'text-blue-300',
  assistant: 'text-emerald-300',
  tool:      'text-amber-300 font-mono text-xs',
  error:     'text-red-400 text-xs',
}
const MSG_LABEL = { system: 'System', user: 'User', assistant: 'Assistant', tool: 'Tool result', error: 'Error' }

function MsgBubble({ msg, highlight }) {
  const [open, setOpen] = useState(true)
  const role = msg.role || 'assistant'
  const rawContent = msg.content || ''

  // assistant with tool_calls but no text → render tool calls as code
  let content = rawContent
  if (!content && msg.tool_calls?.length) {
    content = msg.tool_calls.map(tc =>
      `$ ${tc.function?.name}(${tc.function?.arguments ?? ''})`
    ).join('\n')
  }

  const MAX = 600
  const [expanded, setExpanded] = useState(false)
  const display = expanded || content.length <= MAX ? content : content.slice(0, MAX) + '…'

  if (role === 'system') return null  // skip system prompt in diff view

  return (
    <div className={`mt-2 first:mt-0 ${highlight ? 'ring-1 ring-emerald-500/40 rounded' : ''}`}>
      <div className="text-[10px] font-semibold text-gray-600 mb-0.5 uppercase tracking-wide">
        {MSG_LABEL[role] ?? role}
      </div>
      <pre className={`whitespace-pre-wrap break-words text-xs leading-relaxed ${MSG_STYLE[role] ?? 'text-gray-300'}`}>
        {display}
      </pre>
      {content.length > MAX && (
        <button className="text-[10px] text-indigo-400 mt-0.5 hover:underline" onClick={() => setExpanded(e => !e)}>
          {expanded ? 'less' : `+${content.length - MAX} chars`}
        </button>
      )}
    </div>
  )
}

// ── Single trajectory panel ───────────────────────────────────────────
function TrajectoryPanel({ side, data, highlight }) {
  const passed = data?.passed
  return (
    <div className={`flex-1 min-w-0 rounded-xl border ${passed ? 'border-green-800' : 'border-red-900'} bg-gray-950 flex flex-col`}>
      {/* Panel header */}
      <div className={`flex items-center gap-2 px-4 py-2 rounded-t-xl border-b ${passed ? 'border-green-800 bg-green-950/40' : 'border-red-900 bg-red-950/30'}`}>
        {passed
          ? <CheckCircle size={14} className="text-green-400 shrink-0" />
          : <XCircle size={14} className="text-red-400 shrink-0" />}
        <span className="text-xs font-semibold text-gray-300">{side}</span>
        <span className={`ml-auto text-xs font-bold ${passed ? 'text-green-400' : 'text-red-400'}`}>
          {passed ? 'PASSED' : 'FAILED'}
        </span>
        {data?.elapsed_s != null && (
          <span className="text-[10px] text-gray-600 ml-2">{data.elapsed_s.toFixed(1)}s</span>
        )}
      </div>

      {/* Messages */}
      <div className="p-3 overflow-y-auto max-h-[52vh] scrollbar-thin space-y-1">
        {(data?.trajectory ?? []).map((msg, i) => (
          <MsgBubble key={i} msg={msg} highlight={highlight && msg.role === 'assistant'} />
        ))}
        {!data?.trajectory?.length && (
          <span className="text-gray-600 text-xs">No trajectory saved.</span>
        )}
      </div>

      {/* Grader output */}
      {data?.grade?.output && (
        <div className="px-3 pb-3 pt-1 border-t border-gray-800 mt-auto">
          <div className="text-[10px] text-gray-600 mb-1 uppercase tracking-wide">
            Grader (exit={data.grade.exit_code})
          </div>
          <pre className="text-[10px] text-gray-400 font-mono whitespace-pre-wrap line-clamp-4">
            {data.grade.output}
          </pre>
        </div>
      )}
    </div>
  )
}

// ── Expandable example card ───────────────────────────────────────────
function ExampleCard({ ex, beforeLabel, afterLabel, defaultOpen }) {
  const [open, setOpen] = useState(defaultOpen ?? false)

  return (
    <div className="bg-gray-900 border border-gray-800 rounded-xl overflow-hidden">
      {/* Card header — always visible */}
      <button
        className="w-full flex items-center gap-3 px-4 py-3 text-left hover:bg-gray-800/50 transition-colors"
        onClick={() => setOpen(o => !o)}
      >
        <FlipBadge flip={ex.flip} />
        <span className={`text-xs font-medium ${DIFF_COLOR[ex.difficulty] ?? 'text-gray-400'}`}>
          {ex.difficulty}
        </span>
        <span className="text-xs text-gray-500">{ex.category}</span>
        <span className="text-sm text-gray-200 flex-1 line-clamp-1 ml-2">{ex.instruction}</span>
        <span className="text-gray-600 shrink-0 text-xs font-mono">{ex.task_id}</span>
        {open ? <ChevronUp size={14} className="text-gray-500 shrink-0" /> : <ChevronDown size={14} className="text-gray-500 shrink-0" />}
      </button>

      {/* Expanded: side-by-side trajectories */}
      {open && (
        <div className="px-4 pb-4">
          {/* Instruction */}
          <div className="mb-3 px-3 py-2 bg-gray-800 rounded-lg text-xs text-gray-300 leading-relaxed">
            {ex.instruction}
          </div>

          {/* Panels */}
          <div className="flex gap-3 items-start">
            <TrajectoryPanel
              side={`Before (${beforeLabel})`}
              data={ex.before}
              highlight={false}
            />

            {/* Arrow separator */}
            <div className="flex flex-col items-center justify-center pt-10 shrink-0">
              <ArrowRight size={18} className={ex.flip === 'fail→pass' ? 'text-green-500' : ex.flip === 'pass→fail' ? 'text-red-500' : 'text-gray-600'} />
            </div>

            <TrajectoryPanel
              side={`After (${afterLabel})`}
              data={ex.after}
              highlight={ex.flip === 'fail→pass'}
            />
          </div>
        </div>
      )}
    </div>
  )
}

// ── Main page ─────────────────────────────────────────────────────────
export default function Compare() {
  const [data, setData] = useState(null)
  const [beforeLabel, setBeforeLabel] = useState('')
  const [afterLabel, setAfterLabel] = useState('')
  const [onlyFlips, setOnlyFlips] = useState(true)
  const [filterFlip, setFilterFlip] = useState('all')
  const [loading, setLoading] = useState(false)

  const load = async (bl, al, flips) => {
    setLoading(true)
    const params = new URLSearchParams()
    if (bl) params.set('before_label', bl)
    if (al) params.set('after_label', al)
    params.set('only_flips', flips ? 'true' : 'false')
    try {
      const r = await fetch(`/api/compare?${params}`)
      const j = await r.json()
      setData(j)
      setBeforeLabel(j.before_label ?? '')
      setAfterLabel(j.after_label ?? '')
    } catch {}
    setLoading(false)
  }

  useEffect(() => { load('', '', true) }, [])

  const handleApply = () => load(beforeLabel, afterLabel, onlyFlips)

  const examples = (data?.examples ?? []).filter(e =>
    filterFlip === 'all' || e.flip === filterFlip
  )

  const flipCounts = (data?.examples ?? []).reduce((acc, e) => {
    acc[e.flip] = (acc[e.flip] ?? 0) + 1
    return acc
  }, {})

  return (
    <div className="space-y-4">
      <h1 className="text-xl font-semibold">Before vs After</h1>

      {/* Controls */}
      <div className="bg-gray-900 border border-gray-800 rounded-xl p-4 flex flex-wrap gap-4 items-end">
        <div>
          <label className="text-xs text-gray-500 block mb-1">Before</label>
          <select
            className="bg-gray-800 border border-gray-700 rounded px-3 py-1.5 text-sm text-gray-100 focus:outline-none focus:border-indigo-500"
            value={beforeLabel}
            onChange={e => setBeforeLabel(e.target.value)}
          >
            {(data?.all_labels ?? []).map(l => (
              <option key={l} value={l}>{l}</option>
            ))}
          </select>
        </div>
        <ArrowRight size={16} className="text-gray-600 self-end mb-2" />
        <div>
          <label className="text-xs text-gray-500 block mb-1">After</label>
          <select
            className="bg-gray-800 border border-gray-700 rounded px-3 py-1.5 text-sm text-gray-100 focus:outline-none focus:border-indigo-500"
            value={afterLabel}
            onChange={e => setAfterLabel(e.target.value)}
          >
            {(data?.all_labels ?? []).map(l => (
              <option key={l} value={l}>{l}</option>
            ))}
          </select>
        </div>
        <label className="flex items-center gap-2 text-sm text-gray-400 self-end mb-2 cursor-pointer">
          <input
            type="checkbox"
            checked={onlyFlips}
            onChange={e => setOnlyFlips(e.target.checked)}
            className="accent-indigo-500"
          />
          Changed tasks only
        </label>
        <button
          onClick={handleApply}
          disabled={loading}
          className="px-4 py-1.5 bg-indigo-600 hover:bg-indigo-500 text-white rounded text-sm transition-colors self-end mb-2 disabled:opacity-50"
        >
          {loading ? 'Loading…' : 'Apply'}
        </button>
      </div>

      {/* Summary stats */}
      {data && (
        <div className="flex gap-3 flex-wrap">
          {[
            { key: 'all', label: 'All', count: data.examples.length },
            { key: 'fail→pass', label: 'Improved', count: flipCounts['fail→pass'] ?? 0 },
            { key: 'pass→fail', label: 'Regressed', count: flipCounts['pass→fail'] ?? 0 },
            { key: 'same_pass', label: 'Stable pass', count: flipCounts['same_pass'] ?? 0 },
            { key: 'same_fail', label: 'Stable fail', count: flipCounts['same_fail'] ?? 0 },
          ].map(({ key, label, count }) => (
            <button
              key={key}
              onClick={() => setFilterFlip(key)}
              className={`px-3 py-1.5 rounded-lg text-sm transition-colors border ${
                filterFlip === key
                  ? 'bg-indigo-600 border-indigo-500 text-white'
                  : 'bg-gray-900 border-gray-800 text-gray-400 hover:text-white'
              }`}
            >
              {label} <span className="ml-1 text-xs opacity-70">{count}</span>
            </button>
          ))}
        </div>
      )}

      {/* No data state */}
      {!loading && data && data.examples.length === 0 && (
        <div className="text-gray-500 text-sm text-center py-16 bg-gray-900 rounded-xl border border-gray-800">
          {data.all_labels.length === 0 ? (
            <>
              No eval trajectories saved yet.{' '}
              <code className="bg-gray-800 px-1 rounded">python orchestrator.py baseline</code>{' '}
              then{' '}
              <code className="bg-gray-800 px-1 rounded">orchestrator.py cycle</code>
            </>
          ) : (
            'No tasks changed between the selected snapshots.'
          )}
        </div>
      )}

      {/* Examples list */}
      <div className="space-y-3">
        {examples.map((ex, i) => (
          <ExampleCard
            key={ex.task_id}
            ex={ex}
            beforeLabel={data?.before_label ?? ''}
            afterLabel={data?.after_label ?? ''}
            defaultOpen={i < 2 && ex.flip === 'fail→pass'}
          />
        ))}
      </div>
    </div>
  )
}
