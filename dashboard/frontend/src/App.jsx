import { Routes, Route, NavLink } from 'react-router-dom'
import { BarChart2, List, Cpu, GitBranch, SplitSquareHorizontal } from 'lucide-react'
import Overview from './pages/Overview.jsx'
import Tasks from './pages/Tasks.jsx'
import Training from './pages/Training.jsx'
import Trajectory from './pages/Trajectory.jsx'
import Compare from './pages/Compare.jsx'

const nav = [
  { to: '/', label: 'Overview', icon: BarChart2 },
  { to: '/compare', label: 'Before vs After', icon: SplitSquareHorizontal },
  { to: '/tasks', label: 'Tasks', icon: List },
  { to: '/training', label: 'Training', icon: Cpu },
  { to: '/trajectory', label: 'Trajectory', icon: GitBranch },
]

export default function App() {
  return (
    <div className="min-h-screen flex flex-col">
      {/* Header */}
      <header className="border-b border-gray-800 px-6 py-3 flex items-center gap-6">
        <span className="text-indigo-400 font-bold text-lg tracking-tight">
          Hermis
        </span>
        <span className="text-gray-500 text-sm">Self-Evolving Agent · Local</span>
        <nav className="ml-auto flex gap-1">
          {nav.map(({ to, label, icon: Icon }) => (
            <NavLink
              key={to}
              to={to}
              end={to === '/'}
              className={({ isActive }) =>
                `flex items-center gap-1.5 px-3 py-1.5 rounded text-sm transition-colors ${
                  isActive
                    ? 'bg-indigo-600 text-white'
                    : 'text-gray-400 hover:text-white hover:bg-gray-800'
                }`
              }
            >
              <Icon size={14} />
              {label}
            </NavLink>
          ))}
        </nav>
      </header>

      {/* Content */}
      <main className="flex-1 p-6">
        <Routes>
          <Route path="/" element={<Overview />} />
          <Route path="/tasks" element={<Tasks />} />
          <Route path="/training" element={<Training />} />
          <Route path="/compare" element={<Compare />} />
          <Route path="/trajectory" element={<Trajectory />} />
        </Routes>
      </main>
    </div>
  )
}
