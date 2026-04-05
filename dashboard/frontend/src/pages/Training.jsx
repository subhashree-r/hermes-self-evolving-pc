import { useEffect, useState } from 'react'
import { Play, RefreshCw } from 'lucide-react'

function fmt(s) {
  if (s < 60) return `${Math.round(s)}s`
  return `${Math.floor(s / 60)}m ${Math.round(s % 60)}s`
}

export default function Training() {
  const [status, setStatus] = useState(null)
  const [starting, setStarting] = useState(false)
  const [metrics, setMetrics] = useState([])

  useEffect(() => {
    const load = () => {
      fetch('/api/training/status').then(r => r.json()).then(setStatus).catch(() => {})
      fetch('/api/metrics').then(r => r.json()).then(setMetrics).catch(() => {})
    }
    load()
    const id = setInterval(load, 3000)
    return () => clearInterval(id)
  }, [])

  const handleStart = async () => {
    setStarting(true)
    await fetch('/api/control/start', { method: 'POST' }).catch(() => {})
    setTimeout(() => setStarting(false), 2000)
  }

  const running = status?.running

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <h1 className="text-xl font-semibold">Training</h1>
        <button
          onClick={handleStart}
          disabled={running || starting}
          className={`flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-medium transition-colors ${
            running || starting
              ? 'bg-gray-800 text-gray-500 cursor-not-allowed'
              : 'bg-indigo-600 hover:bg-indigo-500 text-white'
          }`}
        >
          {running ? <RefreshCw size={14} className="animate-spin" /> : <Play size={14} />}
          {running ? 'Running…' : 'Start cycle'}
        </button>
      </div>

      {/* Status card */}
      <div className="bg-gray-900 border border-gray-800 rounded-xl p-5">
        <h2 className="text-sm font-medium text-gray-400 mb-3">Status</h2>
        {running ? (
          <div className="flex items-center gap-3">
            <RefreshCw size={16} className="animate-spin text-indigo-400" />
            <span className="text-green-400 text-sm">
              Training in progress · {status?.elapsed_s != null ? fmt(status.elapsed_s) : ''}
            </span>
          </div>
        ) : (
          <span className="text-gray-400 text-sm">
            {status?.exit_code != null
              ? `Last run exited with code ${status.exit_code}`
              : 'Idle'}
          </span>
        )}
      </div>

      {/* Metrics history */}
      <div className="bg-gray-900 border border-gray-800 rounded-xl p-5">
        <h2 className="text-sm font-medium text-gray-400 mb-3">Cycle History</h2>
        {metrics.length === 0 ? (
          <p className="text-gray-500 text-sm">No cycles run yet.</p>
        ) : (
          <div className="space-y-3">
            {metrics.map((m, i) => (
              <div
                key={i}
                className="flex items-center gap-4 text-sm border-b border-gray-800 pb-3 last:border-0 last:pb-0"
              >
                <span className="text-gray-500 w-16">Cycle {m.cycle}</span>
                <span className="text-gray-300">
                  {m.pre_rate != null ? `${(m.pre_rate * 100).toFixed(1)}%` : '—'}
                  {m.post_rate != null && (
                    <>
                      {' → '}
                      <span className="text-indigo-400">{(m.post_rate * 100).toFixed(1)}%</span>
                    </>
                  )}
                </span>
                {m.delta_pp != null && (
                  <span className={m.delta_pp > 0 ? 'text-green-400 ml-auto' : 'text-gray-500 ml-auto'}>
                    {m.delta_pp > 0 ? '+' : ''}{m.delta_pp.toFixed(1)}pp
                  </span>
                )}
                {m.n_successes != null && (
                  <span className="text-gray-600 text-xs">{m.n_successes} successes</span>
                )}
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Architecture diagram (text) */}
      <div className="bg-gray-900 border border-gray-800 rounded-xl p-5">
        <h2 className="text-sm font-medium text-gray-400 mb-3">Pipeline</h2>
        <pre className="text-xs text-gray-400 font-mono leading-relaxed">
{`Eval tasks (fixed, 30)   Training tasks (70)
     │                         │
     ▼                         ▼
 [vLLM + ReAct]          k=4 rollouts each
     │                         │
 pass/fail score      ┌────────┴────────┐
     │                │                 │
  metrics.jsonl    successes         failures
                      │                 │
                   SFT data         GRPO pairs
                      │                 │
                      └────────┬────────┘
                               ▼
                     [Unsloth SFT ~45s]
                               ▼
                     [Unsloth GRPO ~3-5m]
                               ▼
                       new LoRA adapter
                               ▼
                       hot-swap → vLLM`}
        </pre>
      </div>
    </div>
  )
}
