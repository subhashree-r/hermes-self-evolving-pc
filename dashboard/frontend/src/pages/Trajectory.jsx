import { useState } from 'react'
import { Search } from 'lucide-react'

const ROLE_STYLE = {
  system: 'text-gray-500 text-xs',
  user: 'text-blue-300',
  assistant: 'text-green-300',
  tool: 'text-yellow-300 font-mono text-xs',
  error: 'text-red-400 text-xs',
}

const ROLE_LABEL = {
  system: 'System',
  user: 'User',
  assistant: 'Assistant',
  tool: 'Tool result',
  error: 'Error',
}

function Message({ msg }) {
  const [expanded, setExpanded] = useState(false)
  const role = msg.role || 'assistant'
  const content = msg.content || ''
  const MAX = 500

  return (
    <div className="border-t border-gray-800 pt-3 mt-3 first:border-0 first:pt-0 first:mt-0">
      <div className="text-xs font-medium text-gray-500 mb-1">
        {ROLE_LABEL[role] ?? role}
      </div>
      <pre
        className={`whitespace-pre-wrap break-words text-sm leading-relaxed ${ROLE_STYLE[role] ?? 'text-gray-300'}`}
      >
        {expanded || content.length <= MAX
          ? content
          : content.slice(0, MAX) + '…'}
      </pre>
      {content.length > MAX && (
        <button
          className="text-xs text-indigo-400 mt-1 hover:underline"
          onClick={() => setExpanded(e => !e)}
        >
          {expanded ? 'Show less' : 'Show more'}
        </button>
      )}
    </div>
  )
}

export default function Trajectory() {
  const [taskId, setTaskId] = useState('')
  const [cycleN, setCycleN] = useState(1)
  const [attempt, setAttempt] = useState(0)
  const [data, setData] = useState(null)
  const [err, setErr] = useState('')

  const load = async () => {
    setErr('')
    setData(null)
    try {
      const r = await fetch(`/api/trajectory/${encodeURIComponent(taskId)}/${cycleN}/${attempt}`)
      if (!r.ok) {
        const j = await r.json().catch(() => ({}))
        throw new Error(j.detail ?? `HTTP ${r.status}`)
      }
      setData(await r.json())
    } catch (e) {
      setErr(e.message)
    }
  }

  return (
    <div className="space-y-6">
      <h1 className="text-xl font-semibold">Trajectory Viewer</h1>

      {/* Selector */}
      <div className="bg-gray-900 border border-gray-800 rounded-xl p-5 flex flex-wrap gap-3 items-end">
        <div>
          <label className="text-xs text-gray-500 block mb-1">Task ID</label>
          <input
            className="bg-gray-800 border border-gray-700 rounded px-3 py-1.5 text-sm text-gray-100 w-48 focus:outline-none focus:border-indigo-500"
            value={taskId}
            onChange={e => setTaskId(e.target.value)}
            placeholder="task_001"
          />
        </div>
        <div>
          <label className="text-xs text-gray-500 block mb-1">Cycle</label>
          <input
            type="number" min={0}
            className="bg-gray-800 border border-gray-700 rounded px-3 py-1.5 text-sm text-gray-100 w-20 focus:outline-none focus:border-indigo-500"
            value={cycleN}
            onChange={e => setCycleN(+e.target.value)}
          />
        </div>
        <div>
          <label className="text-xs text-gray-500 block mb-1">Attempt</label>
          <input
            type="number" min={0}
            className="bg-gray-800 border border-gray-700 rounded px-3 py-1.5 text-sm text-gray-100 w-20 focus:outline-none focus:border-indigo-500"
            value={attempt}
            onChange={e => setAttempt(+e.target.value)}
          />
        </div>
        <button
          onClick={load}
          className="flex items-center gap-2 px-4 py-1.5 bg-indigo-600 hover:bg-indigo-500 text-white rounded text-sm transition-colors"
        >
          <Search size={14} /> Load
        </button>
      </div>

      {err && (
        <div className="text-red-400 text-sm bg-red-950 border border-red-900 rounded-lg px-4 py-3">
          {err}
        </div>
      )}

      {data && (
        <div className="space-y-4">
          {/* Header */}
          <div className="flex items-center gap-4 flex-wrap text-sm">
            <span className="font-mono text-gray-400">{data.task_id}</span>
            <span className={data.passed ? 'text-green-400' : 'text-red-400'}>
              {data.passed ? '✓ PASSED' : '✗ FAILED'}
            </span>
            <span className="text-gray-500">
              {data.elapsed_s != null ? `${data.elapsed_s.toFixed(1)}s` : ''}
            </span>
          </div>

          {/* Grade output */}
          {data.grade && (
            <div className="bg-gray-900 border border-gray-800 rounded-xl p-4">
              <div className="text-xs text-gray-500 mb-2">Grader output (exit={data.grade.exit_code})</div>
              <pre className="text-xs text-gray-300 font-mono whitespace-pre-wrap">{data.grade.output}</pre>
            </div>
          )}

          {/* Trajectory */}
          <div className="bg-gray-900 border border-gray-800 rounded-xl p-5 scrollbar-thin overflow-y-auto max-h-[60vh]">
            <div className="text-xs text-gray-500 mb-3">{data.trajectory?.length ?? 0} messages</div>
            {(data.trajectory ?? []).map((msg, i) => (
              <Message key={i} msg={msg} />
            ))}
          </div>
        </div>
      )}
    </div>
  )
}
