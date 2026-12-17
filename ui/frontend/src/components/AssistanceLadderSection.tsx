import React, { useState } from 'react';
import {
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Eye,
  Lock,
  ShieldAlert,
  Sparkles,
} from 'lucide-react';
import { HintItem } from '../types';

interface AssistanceLadderSectionProps {
  ladder: HintItem[];
  operation: string;
  opCap: number;
  questionMode: 'MODE_A_DATASET_REPLAY' | 'MODE_B_CUSTOM_QUESTION';
  familySelections?: Partial<Record<'A' | 'B' | 'C', { actualLevel: number; requestedLevel: number; route: string }>>;
  activeRoleplayLevel?: number | null;
}

const LEVEL_STYLES: Record<number, { border: string; bg: string; badge: string; label: string }> = {
  0: {
    border: 'border-slate-300',
    bg: 'bg-white',
    badge: 'bg-slate-100 text-slate-800 border-slate-300',
    label: 'Level 0 · No Assistance',
  },
  1: {
    border: 'border-cyan-500/75',
    bg: 'neon-card-cyan',
    badge: 'bg-cyan-50 text-cyan-800 border-cyan-200',
    label: 'Level 1 · Metacognitive Cue',
  },
  2: {
    border: 'border-sky-500/75',
    bg: 'neon-card-cyan',
    badge: 'bg-sky-50 text-sky-800 border-sky-200',
    label: 'Level 2 · Conceptual Hint',
  },
  3: {
    border: 'border-purple-500/75',
    bg: 'neon-card-purple',
    badge: 'bg-purple-50 text-purple-800 border-purple-200',
    label: 'Level 3 · Partial Scaffold',
  },
  4: {
    border: 'border-emerald-500/75',
    bg: 'neon-card-emerald',
    badge: 'bg-emerald-50 text-emerald-800 border-emerald-200',
    label: 'Level 4 · Full Assistance',
  },
};

export const AssistanceLadderSection: React.FC<AssistanceLadderSectionProps> = ({
  ladder,
  operation,
  opCap,
  questionMode,
  familySelections,
  activeRoleplayLevel,
}) => {
  const [expandedCards, setExpandedCards] = useState<Record<number, boolean>>({});
  const [previewUnlocked, setPreviewUnlocked] = useState<Record<number, boolean>>({});

  if (!ladder || ladder.length === 0) return null;

  return (
    <section className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="text-base font-bold text-slate-900">
            E. Five-Level Progressive Assistance Ladder (L0 Independent &rarr; L4 Full Solution)
          </h3>
          <p className="text-xs text-slate-600">
            Operation <code className="font-mono font-semibold text-purple-700">{operation}</code> enforces cap{' '}
            <strong className="text-amber-700">L{opCap}</strong>: levels above L{opCap} are locked from policy delivery (educational preview remains strictly separated).
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2 text-[11px] font-mono">
          <span className="px-2.5 py-1 rounded-full bg-slate-100 border border-slate-200 text-slate-700">
            Cap: L0–L{opCap} Permitted
          </span>
          {opCap < 4 && (
            <span className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full bg-amber-50 border border-amber-300 text-amber-900">
              <Lock className="w-3 h-3" />
              <span>L{opCap + 1}–L4 Locked by Operation Cap</span>
            </span>
          )}
        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-5 gap-3.5">
        {ladder.map((item) => {
          const lv = item.level;
          const st = LEVEL_STYLES[lv] || LEVEL_STYLES[0];
          const blocked = Boolean(item.blocked_by_cap);
          const isOpen = Boolean(expandedCards[lv]);
          const showPreview = Boolean(previewUnlocked[lv]);

          const matchedFamilies = (['A', 'B', 'C'] as const).filter(
            (fam) => familySelections?.[fam]?.actualLevel === lv
          );
          const isRoleplayActive = activeRoleplayLevel === lv;

          return (
            <div
              key={lv}
              className={`rounded-2xl border-2 p-4 flex flex-col justify-between space-y-3 transition-all ${
                blocked
                  ? 'border-slate-300 bg-slate-50/90 opacity-90'
                  : `${st.border} ${st.bg}`
              } ${
                matchedFamilies.length > 0 || isRoleplayActive
                  ? 'ring-2 ring-cyan-500 ring-offset-2 ring-offset-white shadow-md'
                  : ''
              }`}
            >
              <div className="space-y-2.5">
                {/* Level Header & Lock / Selected Badges */}
                <div className="flex items-start justify-between gap-2">
                  <span className={`px-2.5 py-0.5 rounded-full text-[11px] font-mono font-bold border ${st.badge}`}>
                    {st.label}
                  </span>
                  {blocked ? (
                    <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-mono font-semibold bg-amber-100 text-amber-900 border border-amber-300">
                      <Lock className="w-3 h-3" />
                      <span>Locked</span>
                    </span>
                  ) : (
                    <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-mono font-semibold bg-emerald-50 text-emerald-800 border border-emerald-200">
                      <CheckCircle2 className="w-3 h-3" />
                      <span>Permitted</span>
                    </span>
                  )}
                </div>

                {/* Highlight pills for Families A/B/C or Conversational Assistant */}
                {(matchedFamilies.length > 0 || isRoleplayActive) && (
                  <div className="flex flex-wrap gap-1">
                    {matchedFamilies.map((f) => (
                      <span
                        key={f}
                        className="px-2 py-0.5 rounded-full text-[10px] font-mono font-bold bg-gradient-to-r from-cyan-500 to-blue-600 text-white shadow-sm"
                      >
                        Selected: Family {f}
                      </span>
                    ))}
                    {isRoleplayActive && (
                      <span className="px-2 py-0.5 rounded-full text-[10px] font-mono font-bold bg-slate-900 text-white">
                        Role-Play Current
                      </span>
                    )}
                  </div>
                )}

                {/* Purpose */}
                <p className="text-[11px] text-slate-700 leading-snug font-medium">
                  {item.purpose || item.rule_text}
                </p>

                {/* Hint Content or Locked Educational Preview */}
                {blocked ? (
                  <div className="rounded-xl bg-white border border-amber-200 p-2.5 space-y-2 text-[11px]">
                    <div className="flex items-start gap-1.5 text-amber-900 font-medium">
                      <ShieldAlert className="w-3.5 h-3.5 mt-0.5 shrink-0 text-amber-600" />
                      <span>
                        Policy Delivery Blocked: <strong>{operation}</strong> is capped at <strong>L{opCap}</strong>.
                      </span>
                    </div>
                    {questionMode === 'MODE_A_DATASET_REPLAY' && (
                      <>
                        <button
                          onClick={() => setPreviewUnlocked((p) => ({ ...p, [lv]: !p[lv] }))}
                          className="inline-flex items-center gap-1 px-2 py-1 rounded-lg bg-slate-100 hover:bg-slate-200 text-slate-700 font-mono text-[10px]"
                        >
                          <Eye className="w-3 h-3" />
                          <span>{showPreview ? 'Hide Read-Only Archive Preview' : 'Read-Only Archive Preview (Never Delivered)'}</span>
                        </button>
                        {showPreview && (
                          <pre className="text-[11px] font-mono text-slate-600 bg-slate-50 border border-slate-200 rounded p-2 whitespace-pre-wrap max-h-36 overflow-y-auto">
                            {item.text}
                          </pre>
                        )}
                      </>
                    )}
                  </div>
                ) : (
                  <div className="rounded-xl bg-white border border-slate-200 p-2.5">
                    <pre className="text-[11px] text-slate-800 whitespace-pre-wrap font-sans leading-relaxed max-h-40 overflow-y-auto">
                      {item.text}
                    </pre>
                  </div>
                )}
              </div>

              {/* Footer Meta + Expandable Technical Inspection */}
              <div className="space-y-2 pt-1 border-t border-slate-200/80">
                <div className="flex flex-wrap items-center justify-between gap-1 text-[10px] font-mono">
                  <span className="px-2 py-0.5 rounded-full bg-white border border-slate-200 text-slate-700">
                    src: {item.source}
                  </span>
                  <span
                    className={`px-2 py-0.5 rounded-full border ${
                      item.compliant && !item.leakage_flag
                        ? 'bg-emerald-50 text-emerald-800 border-emerald-200'
                        : 'bg-amber-50 text-amber-800 border-amber-200'
                    }`}
                  >
                    {item.source === 'live_llm_required'
                      ? 'Live LLM Off'
                      : item.compliant && !item.leakage_flag
                      ? 'Validated OK'
                      : (item.reasons || []).join(',') || 'Flagged'}
                  </span>
                </div>

                <button
                  onClick={() => setExpandedCards((p) => ({ ...p, [lv]: !p[lv] }))}
                  className="w-full flex items-center justify-between px-2.5 py-1 rounded-lg bg-slate-100/90 hover:bg-slate-200/80 text-[10px] font-mono text-slate-700"
                >
                  <span className="inline-flex items-center gap-1">
                    <Sparkles className="w-3 h-3 text-cyan-600" />
                    <span>Technical Inspection</span>
                  </span>
                  {isOpen ? <ChevronUp className="w-3 h-3" /> : <ChevronDown className="w-3 h-3" />}
                </button>

                {isOpen && (
                  <div className="rounded-lg bg-slate-50 border border-slate-200 p-2.5 text-[10px] font-mono text-slate-700 space-y-1">
                    <div>
                      <strong>Rule:</strong> {item.rule_text}
                    </div>
                    <div>
                      <strong>Cap Status:</strong> {item.cap_reason}
                    </div>
                    <div>
                      <strong>Max Tokens:</strong> {item.max_new_tokens ?? 0}
                    </div>
                    {item.answer_conditioned && (
                      <div className="text-rose-700">
                        <strong>Answer-Conditioned:</strong> True (uses dataset reference solution / gold label)
                      </div>
                    )}
                    {item.rules_yaml && Object.keys(item.rules_yaml).length > 0 && (
                      <div className="break-all">
                        <strong>Validator thresholds:</strong> {JSON.stringify(item.rules_yaml)}
                      </div>
                    )}
                  </div>
                )}
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
};
