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
  return (
    <header className="fixed top-3 left-0 right-0 z-50 flex justify-center px-4 pointer-events-none">
      <nav className="pointer-events-auto flex items-center justify-between gap-3 px-3 py-2 rounded-full backdrop-blur-md max-w-7xl w-full bg-white/95 border border-[#E2E8F0] shadow-[0_10px_32px_rgba(15,23,42,0.08)]">
        <button
          onClick={() => onTabChange('overview')}
          className="flex items-center gap-2.5 pl-2 pr-3 py-1 rounded-full hover:bg-[#F1F5F9] transition-colors text-left"
        >
          <span className="flex items-center justify-center w-8 h-8 rounded-full bg-gradient-to-br from-cyan-500 to-blue-600 shadow-[0_4px_14px_rgba(6,182,212,0.35)]">
            <Cpu className="w-4 h-4 text-white stroke-[2.2]" />
          </span>
          <span className="font-semibold tracking-tight text-sm sm:text-base text-[#0F172A]">
            HumanFirst<span className="text-[#0891B2]">-Route</span>
          </span>
        </button>

        <div className="flex items-center gap-1 p-1 rounded-full overflow-x-auto bg-[#F1F5F9] border border-[#E2E8F0]">
          {TABS.map((tab) => {
            const isActive = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                onClick={() => onTabChange(tab.id)}
                className={`flex items-center gap-1.5 px-3.5 py-1.5 rounded-full text-xs sm:text-sm font-medium whitespace-nowrap transition-all duration-200 ${
                  isActive
                    ? 'bg-gradient-to-r from-cyan-500 to-blue-600 text-white font-semibold shadow-[0_4px_14px_rgba(6,182,212,0.35)]'
                    : 'text-[#64748B] hover:text-[#0F172A] hover:bg-white'
                }`}
              >
                {tab.icon}
                <span>{tab.label}</span>
              </button>
            );
          })}
        </div>

        <div className="hidden lg:flex items-center gap-2 px-3.5 py-1.5 rounded-full text-[11px] font-mono border bg-[#F8FAFC] border-[#E2E8F0] text-[#0F172A]">
          <span className="w-2 h-2 rounded-full bg-[#059669]" />
          <span>CPU Sim · Replay v2</span>
          <span className="text-slate-300">|</span>
          <span className={liveLlmAvailable ? 'text-[#059669] font-semibold' : 'text-[#64748B]'}>
            {liveLlmAvailable ? 'Live Qwen Ready' : 'Live LLM: Off'}
          </span>
        </div>
      </nav>
    </header>
  );
};
