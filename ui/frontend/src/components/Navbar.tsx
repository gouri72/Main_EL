import React from 'react';
import { Activity, BarChart3, Cpu, Sparkles } from 'lucide-react';
import { TabId } from '../types';

interface NavbarProps {
  activeTab: TabId;
  onTabChange: (tab: TabId) => void;
  family: string;
  profile: string;
  policy: string;
}

const TABS: { id: TabId; label: string; icon: React.ReactNode }[] = [
  { id: 'overview', label: 'Overview', icon: <Sparkles className="w-4 h-4" /> },
  { id: 'sim', label: 'Live Sim', icon: <Activity className="w-4 h-4" /> },
  { id: 'benchmarks', label: 'Benchmarks', icon: <BarChart3 className="w-4 h-4" /> },
];

export const Navbar: React.FC<NavbarProps> = ({
  activeTab,
  onTabChange,
  family,
  profile,
  policy,
}) => {
  return (
    <header className="fixed top-4 left-0 right-0 z-50 flex justify-center px-4 pointer-events-none">
      <nav className="pointer-events-auto flex items-center justify-between gap-4 px-3 py-2 rounded-full bg-zinc-950/80 backdrop-blur-md border border-white/10 shadow-[0_12px_40px_rgba(0,0,0,0.65)] max-w-5xl w-full">
        {/* Brand Logo */}
        <button
          onClick={() => onTabChange('overview')}
          className="flex items-center gap-2.5 pl-2 pr-3 py-1 rounded-full hover:bg-white/5 transition-colors text-left"
        >
          <span className="flex items-center justify-center w-8 h-8 rounded-full bg-gradient-to-br from-cyan-400 to-blue-600 shadow-[0_0_16px_rgba(34,211,238,0.45)]">
            <Cpu className="w-4 h-4 text-zinc-950 stroke-[2.4]" />
          </span>
          <span className="font-semibold tracking-tight text-sm sm:text-base text-white">
            HumanFirst<span className="text-cyan-400">-Route</span>
          </span>
        </button>

        {/* Center Nav Pills */}
        <div className="flex items-center gap-1 bg-zinc-900/80 border border-white/5 p-1 rounded-full">
          {TABS.map((tab) => {
            const isActive = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                onClick={() => onTabChange(tab.id)}
                className={`flex items-center gap-2 px-4 py-1.5 rounded-full text-xs sm:text-sm font-medium transition-all duration-200 ${
                  isActive
                    ? 'bg-gradient-to-r from-cyan-500 to-blue-600 text-zinc-950 font-semibold shadow-[0_0_20px_rgba(34,211,238,0.45)]'
                    : 'text-zinc-400 hover:text-zinc-100 hover:bg-white/5'
                }`}
              >
                {tab.icon}
                <span>{tab.label}</span>
              </button>
            );
          })}
        </div>

        {/* Active Session Pill */}
        <div className="hidden md:flex items-center gap-2 px-3.5 py-1.5 rounded-full bg-zinc-900/90 border border-white/10 text-xs font-mono text-zinc-300">
          <span className="w-2 h-2 rounded-full bg-emerald-400 shadow-[0_0_8px_rgba(16,185,129,0.8)] animate-pulse" />
          <span>Family {family}</span>
          <span className="text-zinc-600">·</span>
          <span className="text-cyan-300">{profile}</span>
          <span className="text-zinc-600">·</span>
          <span className="text-purple-300">{policy}</span>
        </div>
      </nav>
    </header>
  );
};
