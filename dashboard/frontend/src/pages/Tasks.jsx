import { useEffect, useState } from 'react'
import { CheckCircle, XCircle, Minus } from 'lucide-react'

const DIFF_COLOR = {
  easy: 'text-green-400',
  medium: 'text-yellow-400',
  hard: 'text-orange-400',
  extreme: 'text-red-400',
}

function PassBadge({ passed }) {
  if (passed === true) return <CheckCircle size={16} className="text-green-400" />
  if (passed === false) return <XCircle size={16} className="text-red-400" />
  return <Minus size={16} className="text-gray-600" />
}

export default function Tasks() {
  const [tasks, setTasks] = useState([])
  const [filter, setFilter] = useState('all')

  useEffect(() => {
    fetch('/api/tasks').then(r => r.json()).then(setTasks).catch(() => {})
  }, [])

  const filtered = tasks.filter(t => {
    if (filter === 'pass') return t.latest_passed === true
    if (filter === 'fail') return t.latest_passed === false
    if (filter === 'unseen') return t.latest_passed === null
    return true
  })

  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between">
        <h1 className="text-xl font-semibold">Eval Tasks</h1>
        <div className="flex gap-1 text-sm">
          {['all', 'pass', 'fail', 'unseen'].map(f => (
            <button
              key={f}
              onClick={() => setFilter(f)}
              className={`px-3 py-1 rounded transition-colors ${
                filter === f
                  ? 'bg-indigo-600 text-white'
                  : 'text-gray-400 hover:text-white hover:bg-gray-800'
              }`}
            >
              {f}
            </button>
          ))}
        </div>
      </div>

      <div className="text-gray-500 text-sm">{filtered.length} tasks</div>

      <div className="space-y-2">
        {filtered.map(t => (
          <div
            key={t.id}
            className="bg-gray-900 border border-gray-800 rounded-lg px-4 py-3 flex items-start gap-4"
          >
            <PassBadge passed={t.latest_passed} />
            <div className="flex-1 min-w-0">
              <div className="flex items-center gap-2 flex-wrap">
                <span className="font-mono text-xs text-gray-500">{t.id}</span>
                <span className={`text-xs font-medium ${DIFF_COLOR[t.difficulty] ?? 'text-gray-400'}`}>
                  {t.difficulty}
                </span>
                <span className="text-xs text-gray-600">{t.category}</span>
                {t.latest_cycle != null && (
                  <span className="text-xs text-gray-600">cycle {t.latest_cycle}</span>
                )}
              </div>
              <p className="text-sm text-gray-300 mt-1 line-clamp-2">{t.instruction}</p>
            </div>
          </div>
        ))}

        {filtered.length === 0 && (
          <div className="text-gray-500 text-sm text-center py-12">
            No tasks found. Run <code className="bg-gray-800 px-1 rounded">python -m benchmark.tblite_loader</code> first.
          </div>
        )}
      </div>
    </div>
  )
}
