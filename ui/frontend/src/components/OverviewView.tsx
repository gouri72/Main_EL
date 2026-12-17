import React, { useEffect, useRef } from 'react';
import { animate, stagger } from 'animejs';
import {
  ArrowRight,
  BrainCircuit,
  GitBranch,
  ShieldCheck,
  Sparkles,
} from 'lucide-react';
import { TabId } from '../types';

interface OverviewViewProps {
  onNavigate: (tab: TabId) => void;
}

export const OverviewView: React.FC<OverviewViewProps> = ({ onNavigate }) => {
  const containerRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const heroTargets = containerRef.current?.querySelectorAll('.overview-hero-el');
    const cardTargets = containerRef.current?.querySelectorAll('.overview-card');

    if (heroTargets && heroTargets.length > 0) {
      animate(heroTargets, {
        translateY: [20, 0],
        opacity: [0, 1],
        duration: 650,
        delay: stagger(80),
        ease: 'outCubic',
      });
    }

    if (cardTargets && cardTargets.length > 0) {
      animate(cardTargets, {
        translateY: [24, 0],
        opacity: [0, 1],
        duration: 720,
        delay: stagger(110, { start: 260 }),
        ease: 'outCubic',
      });
    }
  }, []);

  return (
    <div ref={containerRef} className="max-w-6xl mx-auto pt-32 pb-24 px-4">
      {/* Centered Hero */}
      <section className="text-center max-w-3xl mx-auto space-y-6">
        <div className="overview-hero-el opacity-0 inline-flex items-center gap-2 px-4 py-1.5 rounded-full bg-slate-100 border border-slate-200 text-xs font-medium text-slate-700 shadow-sm">
          <Sparkles className="w-3.5 h-3.5 text-cyan-600" />
          <span>RL Tutoring &amp; Hint Routing Workbench</span>
          <ArrowRight className="w-3.5 h-3.5 text-slate-400" />
        </div>

        <h1 className="overview-hero-el opacity-0 text-4xl sm:text-6xl font-extrabold tracking-tight leading-[1.08] text-slate-900">
          HumanFirst-Route
          <span className="block bg-gradient-to-r from-cyan-600 via-sky-600 to-blue-600 bg-clip-text text-transparent mt-1">
            Adaptive RL Flow
          </span>
        </h1>

        <p className="overview-hero-el opacity-0 text-base sm:text-lg text-slate-600 leading-relaxed max-w-2xl mx-auto">
          Lightweight tabular and linear RL policies learn when to pause AI answers behind a{' '}
          <code className="text-cyan-700 bg-cyan-50 px-1.5 py-0.5 rounded font-mono text-sm border border-cyan-200">
            HUMAN_FIRST
          </code>{' '}
          gate and cap help by cognitive operation—preserving unaided transfer across simulated learners.
        </p>

        <div className="overview-hero-el opacity-0 flex flex-wrap items-center justify-center gap-3 pt-2">
          <button
            onClick={() => onNavigate('studio')}
            className="inline-flex items-center gap-2 px-6 py-3 rounded-full bg-gradient-to-r from-cyan-500 to-blue-600 text-white font-semibold text-sm shadow-[0_8px_24px_rgba(6,182,212,0.35)] hover:brightness-105 transition-all"
          >
            <span>Launch Interactive Tutor</span>
            <ArrowRight className="w-4 h-4" />
          </button>
          <button
            onClick={() => onNavigate('llm')}
            className="inline-flex items-center gap-2 px-5 py-3 rounded-full bg-white border border-emerald-300 text-emerald-800 font-medium text-sm shadow-sm hover:bg-emerald-50 transition-all"
          >
            <span>Hint &amp; LoRA Lab (v2)</span>
          </button>
          <button
            onClick={() => onNavigate('benchmarks')}
            className="inline-flex items-center gap-2 px-5 py-3 rounded-full bg-white border border-slate-300 text-slate-800 font-medium text-sm shadow-sm hover:bg-slate-50 transition-all"
          >
            <span>View Benchmarks</span>
          </button>
        </div>
      </section>

      {/* 3-Column Feature Cards */}
      <section className="grid grid-cols-1 md:grid-cols-3 gap-6 mt-16">
        {/* Card 1: Simulated Learners (Cyan) */}
        <div className="overview-card opacity-0 rounded-2xl border-2 border-cyan-500/70 neon-card-cyan p-7 flex flex-col justify-between space-y-6">
          <div className="space-y-4">
            <div className="flex items-center justify-between">
              <div className="w-11 h-11 rounded-xl bg-gradient-to-br from-cyan-500 to-blue-600 flex items-center justify-center shadow-md">
                <BrainCircuit className="w-6 h-6 text-white" />
              </div>
              <span className="text-[11px] font-mono px-2.5 py-1 rounded-full bg-cyan-50 text-cyan-800 border border-cyan-200 font-medium">
                3 Families · 8 Profiles
              </span>
            </div>
            <h2 className="text-xl font-bold text-slate-900">Simulated Learners</h2>
            <p className="text-sm text-slate-600 leading-relaxed">
              Three behavioral simulator families (<strong className="text-slate-900">A</strong> over-reliance harm,{' '}
              <strong className="text-slate-900">B</strong> transfer-neutral telling,{' '}
              <strong className="text-slate-900">C</strong> practice &amp; forgetting) across 8 profiles from{' '}
              <code className="text-cyan-700 font-mono text-xs">novice</code> to{' '}
              <code className="text-cyan-700 font-mono text-xs">frustration-prone</code>. Hidden mastery stays strictly sealed from the RL agent.
            </p>
          </div>
          <div className="pt-4 border-t border-slate-200 flex items-center justify-between text-xs font-mono text-slate-500">
            <span>Beta(2,2) Observable Estimator</span>
            <span className="text-cyan-700 font-semibold">8-Feature State</span>
          </div>
        </div>

        {/* Card 2: HUMAN_FIRST Router (Purple) */}
        <div className="overview-card opacity-0 rounded-2xl border-2 border-purple-500/70 neon-card-purple p-7 flex flex-col justify-between space-y-6">
          <div className="space-y-4">
            <div className="flex items-center justify-between">
              <div className="w-11 h-11 rounded-xl bg-gradient-to-br from-purple-500 to-fuchsia-600 flex items-center justify-center shadow-md">
                <GitBranch className="w-6 h-6 text-white" />
              </div>
              <span className="text-[11px] font-mono px-2.5 py-1 rounded-full bg-purple-50 text-purple-800 border border-purple-200 font-medium">
                Policy &amp; Caps
              </span>
            </div>
            <h2 className="text-xl font-bold text-slate-900">HUMAN_FIRST Router</h2>
            <p className="text-sm text-slate-600 leading-relaxed">
              Selects between <code className="text-purple-700 font-mono text-xs">HUMAN_FIRST</code> (unaided L0 try first, fallback hint only if stuck) and{' '}
              <code className="text-purple-700 font-mono text-xs">AI_FIRST</code> across 5 levels, enforcing operation caps (
              <code className="text-amber-700 font-mono text-xs">understand_plan &le; 2</code>, <code className="text-amber-700 font-mono text-xs">explain &le; 2</code>).
            </p>
          </div>
          <div className="pt-4 border-t border-slate-200 flex items-center justify-between text-xs font-mono text-slate-500">
            <span>10 Discrete Actions</span>
            <span className="text-purple-700 font-semibold">8 Tasks + Transfer</span>
          </div>
        </div>

        {/* Card 3: Qwen3 Hint Validator (Emerald) */}
        <div className="overview-card opacity-0 rounded-2xl border-2 border-emerald-500/70 neon-card-emerald p-7 flex flex-col justify-between space-y-6">
          <div className="space-y-4">
            <div className="flex items-center justify-between">
              <div className="w-11 h-11 rounded-xl bg-gradient-to-br from-emerald-500 to-teal-600 flex items-center justify-center shadow-md">
                <ShieldCheck className="w-6 h-6 text-white" />
              </div>
              <span className="text-[11px] font-mono px-2.5 py-1 rounded-full bg-emerald-50 text-emerald-800 border border-emerald-200 font-medium">
                Safety Validator
              </span>
            </div>
            <h2 className="text-xl font-bold text-slate-900">Qwen3 Hint Validator</h2>
            <p className="text-sm text-slate-600 leading-relaxed">
              Offline <code className="text-emerald-700 font-mono text-xs">Qwen3-0.6B</code> generates 4,060 cached hint ladders screened for length, question form, syntax validity, and n-gram/gold leakage—zero live LLM calls inside RL training or evaluation.
            </p>
          </div>
          <div className="pt-4 border-t border-slate-200 flex items-center justify-between text-xs font-mono text-slate-500">
            <span>4,060 Cached Hints</span>
            <span className="text-emerald-700 font-semibold">0ms Runtime Lookup</span>
          </div>
        </div>
      </section>
    </div>
  );
};
