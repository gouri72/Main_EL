import React from 'react';
import { BarChart3, Cpu, FlaskConical, MessageSquare, Sparkles } from 'lucide-react';
import { TabId } from '../types';

interface NavbarProps {
  activeTab: TabId;
  onTabChange: (tab: TabId) => void;
  liveLlmAvailable?: boolean;
}

const TABS: { id: TabId; label: string; icon: React.ReactNode }[] = [
  { id: 'overview', label: 'Overview', icon: <Sparkles className="w-4 h-4" /> },
  { id: 'studio', label: 'Interactive Tutor', icon: <MessageSquare className="w-4 h-4" /> },
  { id: 'llm', label: 'Hint & LoRA Lab', icon: <FlaskConical className="w-4 h-4" /> },
  { id: 'benchmarks', label: 'Benchmark Analytics', icon: <BarChart3 className="w-4 h-4" /> },
];

export const Navbar: React.FC<NavbarProps> = ({
  activeTab,
  onTabChange,
  liveLlmAvailable = false,
}) => {
  const isDark = activeTab === 'benchmarks';

  return (
    <header className="fixed top-3 left-0 right-0 z-50 flex justify-center px-4 pointer-events-none">
      <nav
        className={`pointer-events-auto flex items-center justify-between gap-3 px-3 py-2 rounded-full backdrop-blur-md max-w-7xl w-full transition-colors duration-200 ${
          isDark
            ? 'bg-slate-900/90 border border-slate-800 shadow-[0_10px_32px_rgba(0,0,0,0.45)]'
            : 'bg-white/90 border border-slate-200 shadow-[0_10px_32px_rgba(15,23,42,0.08)]'
        }`}
      >
        <button
          onClick={() => onTabChange('overview')}
          className={`flex items-center gap-2.5 pl-2 pr-3 py-1 rounded-full transition-colors text-left ${
            isDark ? 'hover:bg-slate-800' : 'hover:bg-slate-100'
          }`}
        >
          <span className="flex items-center justify-center w-8 h-8 rounded-full bg-gradient-to-br from-cyan-500 to-blue-600 shadow-[0_4px_14px_rgba(6,182,212,0.35)]">
            <Cpu className="w-4 h-4 text-white stroke-[2.2]" />
          </span>
          <span className={`font-semibold tracking-tight text-sm sm:text-base ${isDark ? 'text-slate-100' : 'text-slate-900'}`}>
            HumanFirst<span className={isDark ? 'text-cyan-400' : 'text-cyan-600'}>-Route</span>
          </span>
        </button>

        <div
          className={`flex items-center gap-1 p-1 rounded-full overflow-x-auto ${
            isDark ? 'bg-slate-800/80 border border-slate-700/80' : 'bg-slate-100 border border-slate-200/80'
          }`}
        >
          {TABS.map((tab) => {
            const isActive = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                onClick={() => onTabChange(tab.id)}
                className={`flex items-center gap-1.5 px-3.5 py-1.5 rounded-full text-xs sm:text-sm font-medium whitespace-nowrap transition-all duration-200 ${
                  isActive
                    ? 'bg-gradient-to-r from-cyan-500 to-blue-600 text-white font-semibold shadow-[0_4px_14px_rgba(6,182,212,0.35)]'
                    : isDark
                    ? 'text-slate-300 hover:text-white hover:bg-slate-700/60'
                    : 'text-slate-600 hover:text-slate-900 hover:bg-white'
                }`}
              >
                {tab.icon}
                <span>{tab.label}</span>
              </button>
            );
          })}
        </div>

        <div
          className={`hidden lg:flex items-center gap-2 px-3.5 py-1.5 rounded-full text-[11px] font-mono border ${
            isDark
              ? 'bg-slate-800/90 border-slate-700 text-slate-300'
              : 'bg-slate-50 border-slate-200 text-slate-700'
          }`}
        >
          <span className="w-2 h-2 rounded-full bg-emerald-500" />
          <span>CPU Sim · Replay v2</span>
          <span className={isDark ? 'text-slate-600' : 'text-slate-300'}>|</span>
          <span className={liveLlmAvailable ? 'text-emerald-500 font-semibold' : isDark ? 'text-slate-400' : 'text-slate-500'}>
            {liveLlmAvailable ? 'Live Qwen Ready' : 'Live LLM: Off'}
          </span>
        </div>
      </nav>
    </header>
  );
};
