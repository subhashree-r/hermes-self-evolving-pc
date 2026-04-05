import { useEffect, useState } from 'react'
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, ReferenceLine,
} from 'recharts'
import { TrendingUp, CheckCircle, XCircle, Cpu } from 'lucide-react'

function StatCard({ label, value, sub, icon: Icon, color }) {
  return (
    <div className="bg-gray-900 rounded-xl p-5 flex items-start gap-4 border border-gray-800">
      <div className={`p-2 rounded-lg ${color}`}>
        <Icon size={20} />
      </div>
      <div>
        <div className="text-2xl font-bold">{value}</div>
        <div className="text-gray-400 text-sm">{label}</div>
        {sub && <div className="text-gray-500 text-xs mt-0.5">{sub}</div>}
      </div>
    </div>
  )
}

export default function Overview() {
  const [summary, setSummary] = useState(null)
  const [health, setHealth] = useState(null)

  useEffect(() => {
    const load = () => {
      fetch('/api/metrics/summary').then(r => r.json()).then(setSummary).catch(() => {})
      fetch('/api/health').then(r => r.json()).then(setHealth).catch(() => {})
    }
    load()
    const id = setInterval(load, 5000)
    return () => clearInterval(id)
  }, [])

  const chartData = summary?.per_cycle?.map(c => ({
    cycle: `C${c.cycle}`,
    before: c.pre_rate != null ? +(c.pre_rate * 100).toFixed(1) : null,
    after: c.post_rate != null ? +(c.post_rate * 100).toFixed(1) : null,
  })) ?? []

  const totalDelta = summary?.total_delta_pp
  const baseRate = summary ? (summary.baseline_rate * 100).toFixed(1) : '—'
  const currRate = summary ? (summary.current_rate * 100).toFixed(1) : '—'

  return (
    <div className="space-y-6">
      <h1 className="text-xl font-semibold">Overview</h1>

      {/* Stat cards */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <StatCard
          label="Baseline pass rate"
          value={`${baseRate}%`}
          icon={XCircle}
          color="bg-gray-700 text-gray-300"
        />
        <StatCard
          label="Current pass rate"
          value={`${currRate}%`}
          icon={CheckCircle}
          color="bg-green-900 text-green-400"
        />
        <StatCard
          label="Total improvement"
          value={totalDelta != null ? `+${totalDelta.toFixed(1)}pp` : '—'}
          sub="percentage points"
          icon={TrendingUp}
          color="bg-indigo-900 text-indigo-400"
        />
        <StatCard
          label="vLLM status"
          value={health?.vllm ? 'Online' : 'Offline'}
          sub={health ? 'Checked 5s ago' : '…'}
          icon={Cpu}
          color={health?.vllm ? 'bg-green-900 text-green-400' : 'bg-red-900 text-red-400'}
        />
      </div>

      {/* Pass rate chart */}
      <div className="bg-gray-900 rounded-xl p-5 border border-gray-800">
        <h2 className="text-sm font-medium text-gray-400 mb-4">Pass Rate per Cycle</h2>
        {chartData.length === 0 ? (
          <div className="text-gray-500 text-sm text-center py-10">
            No data yet — run <code className="bg-gray-800 px-1 rounded">python orchestrator.py baseline</code>
          </div>
        ) : (
          <ResponsiveContainer width="100%" height={240}>
            <LineChart data={chartData} margin={{ top: 5, right: 20, left: 0, bottom: 5 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
              <XAxis dataKey="cycle" stroke="#6b7280" tick={{ fontSize: 12 }} />
              <YAxis domain={[0, 100]} stroke="#6b7280" tick={{ fontSize: 12 }} unit="%" />
              <Tooltip
                contentStyle={{ background: '#111827', border: '1px solid #374151', borderRadius: 8 }}
                formatter={(v) => [`${v}%`]}
              />
              <Line
                type="monotone" dataKey="before" name="Before training"
                stroke="#6b7280" strokeWidth={2} dot={{ r: 4 }} connectNulls
              />
              <Line
                type="monotone" dataKey="after" name="After training"
                stroke="#6366f1" strokeWidth={2} dot={{ r: 4 }} connectNulls
              />
            </LineChart>
          </ResponsiveContainer>
        )}
      </div>

      {/* Cycle table */}
      {summary?.per_cycle?.length > 0 && (
        <div className="bg-gray-900 rounded-xl p-5 border border-gray-800 overflow-x-auto">
          <h2 className="text-sm font-medium text-gray-400 mb-3">Cycle Details</h2>
          <table className="w-full text-sm">
            <thead>
              <tr className="text-gray-500 text-left">
                <th className="pb-2 pr-6">Cycle</th>
                <th className="pb-2 pr-6">Before</th>
                <th className="pb-2 pr-6">After</th>
                <th className="pb-2">Δ</th>
              </tr>
            </thead>
            <tbody>
              {summary.per_cycle.map(c => (
                <tr key={c.cycle} className="border-t border-gray-800">
                  <td className="py-2 pr-6 text-gray-300">Cycle {c.cycle}</td>
                  <td className="py-2 pr-6">{c.pre_rate != null ? `${(c.pre_rate*100).toFixed(1)}%` : '—'}</td>
                  <td className="py-2 pr-6">{c.post_rate != null ? `${(c.post_rate*100).toFixed(1)}%` : '—'}</td>
                  <td className={`py-2 font-medium ${c.delta_pp > 0 ? 'text-green-400' : 'text-gray-400'}`}>
                    {c.delta_pp != null ? `${c.delta_pp > 0 ? '+' : ''}${c.delta_pp.toFixed(1)}pp` : '—'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}
