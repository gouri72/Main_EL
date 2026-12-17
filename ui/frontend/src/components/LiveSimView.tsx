import React, { useEffect, useRef, useState } from 'react';
import { createDrawable, createTimeline, stagger } from 'animejs';
import {
  AlertTriangle,
  Bot,
  CheckCircle2,
  Code2,
  FlaskConical,
  Gauge,
  GitCompare,
  HelpCircle,
  Lock,
  Play,
  RotateCcw,
  ShieldCheck,
  Sparkles,
  UserCheck,
  XCircle,
} from 'lucide-react';
import {
  AppConfig,
  DemoState,
  DomainFilter,
  SimCompareResponse,
  SimStartResponse,
  SimStepResponse,
  StudentResponseType,
} from '../types';

interface LiveSimViewProps {
  config: AppConfig | null;
  family: 'A' | 'B' | 'C';
  profile: string;
  policy: string;
  domain: DomainFilter;
  onFamilyChange: (f: 'A' | 'B' | 'C') => void;
  onProfileChange: (p: string) => void;
  onPolicyChange: (pol: string) => void;
  onDomainChange: (d: DomainFilter) => void;
}

interface DemoPreset {
  id: string;
  label: string;
  sub: string;
  family: 'A' | 'B' | 'C';
  profile: string;
  policy: string;
  domain: DomainFilter;
}

const DEMO_PRESETS: DemoPreset[] = [
  {
    id: 'human_first_ladder',
    label: 'Case 1 · Wait-First Tutor',
    sub: 'Starts at Try Alone, steps up 1→5 only when stuck',
    family: 'A',
    profile: 'novice',
    policy: 'linear_q',
    domain: 'coding',
  },
  {
    id: 'frustrated_student',
    label: 'Case 2 · Frustration Tracker',
    sub: 'Clueless/Wrong clicks visibly climb Frustration %',
    family: 'A',
    profile: 'frustration-prone',
    policy: 'rule_adaptive',
    domain: 'coding',
  },
  {
    id: 'ai_first_trap',
    label: 'Case 3 · Instant AI (L4 Dump)',
    sub: 'Skips thinking, shows full code & transfer harm',
    family: 'A',
    profile: 'answer-copying',
    policy: 'always_full',
    domain: 'coding',
  },
  {
    id: 'forgetting_world',
    label: 'Case 4 · Forgetting World (C)',
    sub: 'Mastery decays on mistakes & grows on wins',
    family: 'C',
    profile: 'novice',
    policy: 'linear_q',
    domain: 'coding',
  },
  {
    id: 'science_claims',
    label: 'Case 5 · Science Claim Mode',
    sub: 'Locks onto one SciFact verification claim',
    family: 'A',
    profile: 'novice',
    policy: 'linear_q',
    domain: 'science',
  },
];

const RESPONSE_LABELS: Record<StudentResponseType, string> = {
  clueless: 'Clueless',
  fully_wrong: 'Fully Wrong',
  partially_correct: 'Partially Correct',
  full_correct: 'Full Correct',
};

export const LiveSimView: React.FC<LiveSimViewProps> = ({
  config,
  family,
  profile,
  policy,
  domain,
  onFamilyChange,
  onProfileChange,
  onPolicyChange,
  onDomainChange,
}) => {
  const stageRef = useRef<HTMLDivElement>(null);
  const [interactionMode, setInteractionMode] = useState<'interactive' | 'auto'>('interactive');
  const [session, setSession] = useState<SimStartResponse | null>(null);
  const [demoState, setDemoState] = useState<DemoState | null>(null);

  const [autoStep, setAutoStep] = useState<SimStepResponse | null>(null);
  const [compareData, setCompareData] = useState<SimCompareResponse | null>(null);
  const [compareMode, setCompareMode] = useState<'active' | 'ai_first'>('active');

  const [forceAiFirst, setForceAiFirst] = useState<boolean>(false);
  const [roleplayInput, setRoleplayInput] = useState<string>('How do I implement counting sort in Python?');
  const [roleplayOp, setRoleplayOp] = useState<string>('execute');
  const [customNotice, setCustomNotice] = useState<{ notice: string; suggestions: { task_id: string; domain: 'coding' | 'science'; prompt_preview: string }[] } | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [timelineKey, setTimelineKey] = useState(0);

  const startNewSession = async (
    nextFamily = family,
    nextProfile = profile,
    nextPolicy = policy,
    nextDomain = domain,
    taskIdOverride?: string,
    opOverride?: string
  ) => {
    setBusy(true);
    setError(null);
    setCompareData(null);
    setCompareMode('active');
    setAutoStep(null);
    setForceAiFirst(nextPolicy === 'always_full');
    try {
      const res = await fetch('/api/sim/start', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          family: nextFamily,
          profile: nextProfile,
          policy: nextPolicy,
          domain: nextDomain,
          seed: 42,
          task_id: taskIdOverride ?? null,
          operation: opOverride ?? roleplayOp,
        }),
      });
      if (!res.ok) throw new Error(await res.text());
      const data: SimStartResponse = await res.json();
      setSession(data);
      setDemoState(data.demo_state ?? null);
      setTimelineKey((k) => k + 1);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to start simulation session');
    } finally {
      setBusy(false);
    }
  };

  const handleRoleplayQuestionSubmit = async (explicitTaskId?: string) => {
    if (!roleplayInput.trim() || busy) return;
    setBusy(true);
    setError(null);
    setCustomNotice(null);
    try {
      const res = await fetch('/api/studio/question-submit', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          question_text: roleplayInput.trim(),
          task_id: explicitTaskId ?? null,
          domain: domain === 'science' ? 'science' : 'coding',
          operation: roleplayOp,
          difficulty: 2,
          seed: 42,
        }),
      });
      if (!res.ok) throw new Error(await res.text());
      const data = await res.json();
      if (data.question_mode === 'MODE_A_DATASET_REPLAY' && data.matched_task) {
        const matchedDom = data.matched_task.domain as DomainFilter;
        if (matchedDom !== domain) onDomainChange(matchedDom);
        await startNewSession(family, profile, policy, matchedDom, data.matched_task.task_id, roleplayOp);
      } else {
        setCustomNotice({
          notice: data.notice || 'Custom question detected while Live LLM is Off. Pick a dataset task below.',
          suggestions: data.suggested_tasks || [],
        });
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not submit question');
    } finally {
      setBusy(false);
    }
  };

  useEffect(() => {
    startNewSession(family, profile, policy, domain);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [family, profile, policy, domain]);

  useEffect(() => {
    if (!stageRef.current) return;
    const isAuto = interactionMode === 'auto';
    const activeAuto = compareMode === 'ai_first' && compareData ? compareData.ai_first_full : autoStep;
    const targetMastery = isAuto
      ? activeAuto?.state.mastery ?? session?.initial_mastery ?? 25
      : demoState?.state.mastery ?? 25;
    const targetFrustration = isAuto
      ? activeAuto?.state.frustration ?? 0
      : demoState?.state.frustration ?? 0;

    const root = stageRef.current;
    const conn1 = root.querySelector('.sim-connector-1');
    const conn2 = root.querySelector('.sim-connector-2');
    const unlockedPills = root.querySelectorAll('.sim-cap-unlocked');
    const masteryBar = root.querySelector('.sim-mastery-bar');
    const frustrationBar = root.querySelector('.sim-frustration-bar');
    const hintCard = root.querySelector('.sim-hint-card') as HTMLElement | null;

    if (hintCard) {
      hintCard.style.opacity = '0';
      hintCard.style.transform = 'translateY(18px)';
    }

    const tl = createTimeline({ defaults: { ease: 'outCubic' } });
    if (conn1) {
      tl.add(createDrawable(conn1), { draw: ['0 0', '0 1'], duration: 360, ease: 'inOutQuad' }, 0);
    }
    if (unlockedPills.length > 0) {
      tl.add(unlockedPills, { scale: [0.94, 1.05, 1], duration: 240, delay: stagger(45) }, 220);
    }
    if (conn2) {
      tl.add(createDrawable(conn2), { draw: ['0 0', '0 1'], duration: 360, ease: 'inOutQuad' }, 460);
    }
    if (masteryBar) {
      tl.add(masteryBar, { width: `${Math.max(2, Math.min(100, targetMastery))}%`, duration: 420, ease: 'outExpo' }, 540);
    }
    if (frustrationBar) {
      tl.add(frustrationBar, { width: `${Math.max(0, Math.min(100, targetFrustration))}%`, duration: 420, ease: 'outExpo' }, 560);
    }
    if (hintCard) {
      tl.add(hintCard, { translateY: [18, 0], opacity: [0, 1], duration: 420, ease: 'outCubic' }, 640);
    }
  }, [timelineKey, interactionMode, compareMode]);

  const handleInteractiveAnswer = async (responseType: StudentResponseType) => {
    if (!session || !demoState || busy || demoState.completed) return;
    setBusy(true);
    setError(null);
    try {
      const res = await fetch('/api/sim/interactive/attempt', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          session_id: session.session_id,
          response_type: responseType,
          force_ai_first: forceAiFirst,
        }),
      });
      if (!res.ok) throw new Error(await res.text());
      const next: DemoState = await res.json();
      setDemoState(next);
      setTimelineKey((k) => k + 1);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Attempt failed');
    } finally {
      setBusy(false);
    }
  };

  const handleNextQuestion = async () => {
    if (!session || !demoState?.can_advance || busy) return;
    setBusy(true);
    setError(null);
    try {
      const res = await fetch('/api/sim/interactive/next', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          session_id: session.session_id,
          force_ai_first: forceAiFirst,
        }),
      });
      if (!res.ok) throw new Error(await res.text());
      const next: DemoState = await res.json();
      setDemoState(next);
      setTimelineKey((k) => k + 1);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not advance question');
    } finally {
      setBusy(false);
    }
  };

  const handleRouteToggle = async (nextAiFirst: boolean) => {
    setForceAiFirst(nextAiFirst);
    if (!session || interactionMode !== 'interactive') return;
    try {
      const res = await fetch('/api/sim/interactive/route', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          session_id: session.session_id,
          force_ai_first: nextAiFirst,
        }),
      });
      if (res.ok) {
        const next: DemoState = await res.json();
        setDemoState(next);
        setTimelineKey((k) => k + 1);
      }
    } catch {
      // ignore background sync
    }
  };

  const handleAutoStep = async () => {
    if (!session || busy) return;
    if (autoStep?.done) {
      await startNewSession();
      return;
    }
    setBusy(true);
    setError(null);
    setCompareData(null);
    setCompareMode('active');
    try {
      const res = await fetch('/api/sim/step', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ session_id: session.session_id }),
      });
      if (!res.ok) throw new Error(await res.text());
      const stepData: SimStepResponse = await res.json();
      setAutoStep(stepData);
      setTimelineKey((k) => k + 1);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Auto step failed');
    } finally {
      setBusy(false);
    }
  };

  const handleToggleCompare = async () => {
    if (!session || !autoStep || busy) return;
    if (compareMode === 'ai_first') {
      setCompareMode('active');
      setTimelineKey((k) => k + 1);
      return;
    }
    if (compareData) {
      setCompareMode('ai_first');
      setTimelineKey((k) => k + 1);
      return;
    }
    setBusy(true);
    try {
      const res = await fetch('/api/sim/compare', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ session_id: session.session_id, step_index: autoStep.step }),
      });
      if (!res.ok) throw new Error(await res.text());
      const cmp: SimCompareResponse = await res.json();
      setCompareData(cmp);
      setCompareMode('ai_first');
      setTimelineKey((k) => k + 1);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Comparison failed');
    } finally {
      setBusy(false);
    }
  };

  const applyPreset = (p: DemoPreset) => {
    onFamilyChange(p.family);
    onProfileChange(p.profile);
    onPolicyChange(p.policy);
    onDomainChange(p.domain);
  };

  const displayedAuto = compareMode === 'ai_first' && compareData ? compareData.ai_first_full : autoStep;
  const activeTask = interactionMode === 'auto' ? displayedAuto?.task : demoState?.task;
  const activeHint = interactionMode === 'auto' ? displayedAuto?.hint : demoState?.hint;
  const currentLvl = interactionMode === 'auto' ? displayedAuto?.routing.actual_level ?? 0 : demoState?.current_level ?? 0;
  const activeRoute = interactionMode === 'auto' ? displayedAuto?.routing.route ?? 'HUMAN_FIRST' : demoState?.route ?? 'HUMAN_FIRST';
  const masteryVal = interactionMode === 'auto' ? displayedAuto?.state.mastery ?? session?.initial_mastery ?? 25 : demoState?.state.mastery ?? 25;
  const frustrationVal = interactionMode === 'auto' ? displayedAuto?.state.frustration ?? 0 : demoState?.state.frustration ?? 0;
  const transferDamageVal = interactionMode === 'auto' ? displayedAuto?.state.transfer_damage ?? 0 : demoState?.state.transfer_damage ?? 0;
  const transferGainVal = interactionMode === 'auto' ? displayedAuto?.state.transfer_gain_est ?? 0 : demoState?.state.transfer_gain_est ?? 0;

  return (
    <div ref={stageRef} className="max-w-6xl mx-auto pt-28 pb-44 px-4 space-y-4">
      {/* Student Question Input inside 1-Question Role-Play */}
      <div className="rounded-2xl border border-cyan-300 bg-cyan-50/40 p-3.5 space-y-2.5 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
          <span className="font-bold text-slate-900">Ask / Load a Student Question into 1-Question Role-Play</span>
          <span className="font-mono text-[11px] text-slate-600">Mode A: Dataset Replay · Mode B: Live LLM Off Guard</span>
        </div>
        <div className="flex flex-col sm:flex-row gap-2">
          <textarea
            rows={2}
            value={roleplayInput}
            onChange={(e) => setRoleplayInput(e.target.value)}
            placeholder="Type a student question (e.g., How do I implement counting sort in Python?)"
            className="flex-1 rounded-xl border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900 focus:outline-none focus:border-cyan-500"
          />
          <div className="flex sm:flex-col gap-1.5 justify-between">
            <select
              aria-label="Role-Play Operation"
              value={roleplayOp}
              onChange={(e) => setRoleplayOp(e.target.value)}
              className="rounded-full border border-slate-300 bg-white px-3 py-1.5 text-xs font-mono text-purple-800 font-semibold"
            >
              <option value="understand_plan">understand_plan (cap L2)</option>
              <option value="execute">execute (cap L4)</option>
              <option value="debug_verify">debug_verify (cap L3)</option>
              <option value="explain">explain (cap L2)</option>
            </select>
            <div className="flex gap-1.5">
              <button
                type="button"
                disabled={busy || !roleplayInput.trim()}
                onClick={() => handleRoleplayQuestionSubmit()}
                className="px-4 py-1.5 rounded-full bg-gradient-to-r from-cyan-500 to-blue-600 text-white text-xs font-semibold shadow-sm hover:brightness-105 disabled:opacity-50"
              >
                Load Question
              </button>
              <button
                type="button"
                onClick={() => {
                  setRoleplayInput('');
                  setCustomNotice(null);
                }}
                className="px-3 py-1.5 rounded-full bg-white border border-slate-300 text-slate-700 text-xs"
              >
                Clear
              </button>
            </div>
          </div>
        </div>
        {customNotice && (
          <div className="rounded-xl bg-amber-50 border border-amber-300 p-3 text-xs text-amber-950 space-y-2">
            <div className="font-semibold">{customNotice.notice}</div>
            <div className="flex flex-wrap gap-1.5">
              {customNotice.suggestions.map((s) => (
                <button
                  key={s.task_id}
                  onClick={() => {
                    setRoleplayInput(s.prompt_preview);
                    handleRoleplayQuestionSubmit(s.task_id);
                  }}
                  className="px-2.5 py-1 rounded-full bg-white border border-amber-300 text-cyan-800 font-mono text-[11px] hover:border-cyan-500"
                >
                  Load {s.task_id}: {s.prompt_preview.slice(0, 42)}...
                </button>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* Quick Demo Cases & Mode Switcher */}
      <div className="rounded-2xl border border-slate-200 bg-white/95 backdrop-blur-md p-3.5 space-y-3 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-2 px-1">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-xs font-semibold text-slate-900">Quick Demo Cases</span>
            <span className="text-xs text-slate-500">
              — Stay on ONE question until the student answers <strong className="text-emerald-700">Full Correct</strong> or reaches <strong className="text-amber-700">Level 5 of 5</strong>
            </span>
          </div>

          <div className="flex items-center gap-1 p-0.5 rounded-full bg-slate-100 border border-slate-200 text-[11px] font-mono">
            <button
              onClick={() => setInteractionMode('interactive')}
              className={`px-3 py-1 rounded-full transition-all ${
                interactionMode === 'interactive'
                  ? 'bg-gradient-to-r from-cyan-500 to-blue-600 text-white font-semibold shadow-sm'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Interactive Demo
            </button>
            <button
              onClick={() => setInteractionMode('auto')}
              className={`px-3 py-1 rounded-full transition-all ${
                interactionMode === 'auto'
                  ? 'bg-purple-600 text-white font-semibold shadow-sm'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Auto Simulator
            </button>
          </div>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-2">
          {DEMO_PRESETS.map((p) => {
            const isSelected =
              family === p.family && profile === p.profile && policy === p.policy && domain === p.domain;
            return (
              <button
                key={p.id}
                onClick={() => applyPreset(p)}
                className={`text-left rounded-xl px-3 py-2 border transition-all ${
                  isSelected
                    ? 'bg-cyan-50 border-cyan-500 shadow-sm'
                    : 'bg-slate-50/70 border-slate-200 hover:border-slate-300 hover:bg-slate-100/70'
                }`}
              >
                <div className={`text-xs font-semibold ${isSelected ? 'text-cyan-800' : 'text-slate-900'}`}>
                  {p.label}
                </div>
                <div className="text-[11px] text-slate-600 mt-0.5 leading-snug">{p.sub}</div>
              </button>
            );
          })}
        </div>
      </div>

      {/* Clear 5-Level Assistance Ladder Header Strip (Interactive Mode) */}
      {interactionMode === 'interactive' && demoState && (
        <div className="rounded-2xl border border-slate-200 bg-white/95 backdrop-blur-md px-4 py-3 space-y-2 shadow-sm">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <div className="flex items-center gap-2 font-mono">
              <Lock className="w-3.5 h-3.5 text-cyan-600" />
              <span className="text-cyan-700 font-semibold">
                Locked to Question #{demoState.question_number}
              </span>
              <span className="text-slate-300">·</span>
              <span className="text-slate-600">
                {demoState.completed
                  ? demoState.solved
                    ? 'Solved! Ready for Next Question.'
                    : 'Reached 5th Level of Assistance! Ready for Next Question.'
                  : 'Cannot switch questions until Full Correct or Step 5 of 5.'}
              </span>
            </div>
            <span className="text-xs font-mono text-amber-700 font-semibold">
              Current Assistance: {demoState.level_info.short}
            </span>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-5 gap-2">
            {demoState.all_levels.map((item) => {
              const isCurrent = item.level === demoState.current_level;
              const isPassed = item.level < demoState.current_level;
              return (
                <div
                  key={item.level}
                  className={`rounded-xl px-3 py-2 border text-xs transition-all ${
                    isCurrent
                      ? 'bg-amber-50 border-amber-500 text-amber-950 shadow-sm'
                      : isPassed
                      ? 'bg-emerald-50 border-emerald-300 text-emerald-900'
                      : 'bg-slate-50 border-slate-200 text-slate-500'
                  }`}
                >
                  <div className="font-mono font-bold text-[11px]">{item.short}</div>
                  <div className="text-[10px] opacity-90 mt-0.5 leading-tight">{item.desc}</div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {error && (
        <div className="rounded-xl border border-rose-300 bg-rose-50 px-4 py-3 text-sm text-rose-800 flex items-center justify-between">
          <span>{error}</span>
          <button
            onClick={() => startNewSession()}
            className="text-xs font-mono px-3 py-1 rounded-full bg-rose-100 hover:bg-rose-200 text-rose-900"
          >
            Retry
          </button>
        </div>
      )}

      {/* Split-Stage Theatre */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
        {/* LEFT COLUMN (7 cols): Single Locked Question + Student Response Buttons + Clear Hint Card */}
        <div className="lg:col-span-7 flex flex-col">
          <div className="rounded-2xl border-2 border-cyan-500/75 neon-card-cyan p-6 flex-1 flex flex-col justify-between space-y-4">
            <div className="space-y-4">
              {/* Header */}
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex items-center gap-3">
                  <div className="w-11 h-11 rounded-xl bg-gradient-to-br from-cyan-500 to-blue-600 flex items-center justify-center shadow-md">
                    {activeTask?.domain === 'science' ? (
                      <FlaskConical className="w-5 h-5 text-white" />
                    ) : (
                      <Code2 className="w-5 h-5 text-white" />
                    )}
                  </div>
                  <div>
                    <h2 className="text-lg font-bold text-slate-900">
                      {interactionMode === 'auto'
                        ? `Question #${displayedAuto?.step ?? 1}`
                        : `Question #${demoState?.question_number ?? 1} (Stays Fixed)`}
                    </h2>
                    <p className="text-xs text-slate-600">
                      Domain: <strong className="text-cyan-700">{activeTask?.domain ?? domain}</strong> · Pre-Exam Baseline{' '}
                      <strong className="text-slate-900">{demoState?.state.pre_transfer ?? session?.pre_transfer ?? '—'}%</strong>
                    </p>
                  </div>
                </div>

                {interactionMode === 'interactive' && demoState && (
                  <span
                    className={`text-xs font-mono px-3 py-1 rounded-full border font-semibold ${
                      demoState.completed
                        ? demoState.solved
                          ? 'bg-emerald-50 border-emerald-300 text-emerald-800'
                          : 'bg-amber-50 border-amber-300 text-amber-800'
                        : 'bg-cyan-50 border-cyan-300 text-cyan-800'
                    }`}
                  >
                    {demoState.completed
                      ? demoState.solved
                        ? 'Solved by Student!'
                        : '5th Level Finished'
                      : `Step ${demoState.current_step_of_5} of 5`}
                  </span>
                )}
              </div>

              {/* Question Prompt */}
              <div className="rounded-xl bg-slate-50 border border-slate-200 p-4 space-y-2">
                <div className="text-[11px] uppercase tracking-wider font-mono text-slate-500 font-semibold">
                  Problem Given to Student
                </div>
                <p className="text-sm text-slate-800 whitespace-pre-wrap leading-relaxed max-h-40 overflow-y-auto pr-1">
                  {activeTask?.prompt || 'Click Auto Step -> to begin.'}
                </p>
                {activeTask?.code_snippet && (
                  <pre className="text-xs font-mono text-slate-800 bg-white border border-slate-200 rounded-lg p-3 overflow-x-auto">
                    {activeTask.code_snippet}
                  </pre>
                )}
              </div>

              {/* Student Answer Choices (Interactive Mode) */}
              {interactionMode === 'interactive' && demoState && (
                <div className="rounded-xl bg-cyan-50/60 border-2 border-cyan-300 p-4 space-y-3">
                  {!demoState.completed ? (
                    <>
                      <div className="text-xs font-semibold text-slate-900">
                        Now choose what type of answer the student gives at{' '}
                        <span className="text-amber-700 font-bold">{demoState.level_info.short}</span>:
                      </div>

                      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
                        <button
                          disabled={busy}
                          onClick={() => handleInteractiveAnswer('clueless')}
                          className="rounded-xl p-2.5 border border-slate-300 bg-white hover:border-rose-400 hover:bg-rose-50 text-left transition-all disabled:opacity-50 shadow-sm"
                        >
                          <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-800">
                            <HelpCircle className="w-3.5 h-3.5 text-slate-500" />
                            <span>Clueless</span>
                          </div>
                          <div className="text-[10px] text-rose-600 mt-1 font-medium">
                            Frustration +25% · Next hint
                          </div>
                        </button>

                        <button
                          disabled={busy}
                          onClick={() => handleInteractiveAnswer('fully_wrong')}
                          className="rounded-xl p-2.5 border border-rose-300 bg-rose-50/60 hover:border-rose-500 hover:bg-rose-100/70 text-left transition-all disabled:opacity-50 shadow-sm"
                        >
                          <div className="flex items-center gap-1.5 text-xs font-semibold text-rose-700">
                            <XCircle className="w-3.5 h-3.5" />
                            <span>Fully Wrong</span>
                          </div>
                          <div className="text-[10px] text-rose-700 mt-1 font-medium">
                            Frustration +18% · Next hint
                          </div>
                        </button>

                        <button
                          disabled={busy}
                          onClick={() => handleInteractiveAnswer('partially_correct')}
                          className="rounded-xl p-2.5 border border-amber-300 bg-amber-50/70 hover:border-amber-500 hover:bg-amber-100/70 text-left transition-all disabled:opacity-50 shadow-sm"
                        >
                          <div className="flex items-center gap-1.5 text-xs font-semibold text-amber-800">
                            <AlertTriangle className="w-3.5 h-3.5" />
                            <span>Partially Correct</span>
                          </div>
                          <div className="text-[10px] text-amber-700 mt-1 font-medium">
                            Frustration +9% · Next hint
                          </div>
                        </button>

                        <button
                          disabled={busy}
                          onClick={() => handleInteractiveAnswer('full_correct')}
                          className="rounded-xl p-2.5 border border-emerald-400 bg-emerald-50 hover:border-emerald-600 hover:bg-emerald-100 text-left transition-all disabled:opacity-50 shadow-sm"
                        >
                          <div className="flex items-center gap-1.5 text-xs font-semibold text-emerald-800">
                            <CheckCircle2 className="w-3.5 h-3.5" />
                            <span>Full Correct</span>
                          </div>
                          <div className="text-[10px] text-emerald-700 mt-1 font-medium">
                            Solved! Calms −25% · Unlocks Next
                          </div>
                        </button>
                      </div>
                    </>
                  ) : (
                    <div className="flex flex-wrap items-center justify-between gap-3">
                      <div className="space-y-1">
                        <div className="text-sm font-bold text-slate-900 flex items-center gap-2">
                          <CheckCircle2 className="w-4 h-4 text-emerald-600" />
                          <span>
                            {demoState.solved
                              ? `Student got the Full Correct answer at ${demoState.level_info.short}!`
                              : 'Reached the 5th Level of Assistance (Full Solution)!'}
                          </span>
                        </div>
                        <p className="text-xs text-slate-600">
                          Question is now complete. Click <strong className="text-cyan-700">Next Question &rarr;</strong> to move on.
                        </p>
                      </div>
                      <button
                        onClick={handleNextQuestion}
                        disabled={busy}
                        className="inline-flex items-center gap-2 px-5 py-2.5 rounded-full text-xs sm:text-sm font-semibold bg-gradient-to-r from-cyan-500 to-blue-600 text-white shadow-md hover:brightness-105 transition-all"
                      >
                        <span>Next Question &rarr;</span>
                      </button>
                    </div>
                  )}

                  {/* Plain-English Attempt Timeline on This Question */}
                  {demoState.attempts.length > 0 && (
                    <div className="pt-2 border-t border-cyan-200 space-y-1.5">
                      <div className="text-[10px] uppercase tracking-wider font-mono text-slate-500 font-semibold">
                        Attempts on Question #{demoState.question_number}
                      </div>
                      <div className="space-y-1 max-h-28 overflow-y-auto pr-1">
                        {demoState.attempts.map((a) => (
                          <div
                            key={a.attempt_no}
                            className="flex flex-wrap items-center justify-between gap-2 text-xs bg-white border border-slate-200 rounded-lg px-3 py-1.5"
                          >
                            <span className="text-slate-700">
                              <strong>Attempt {a.attempt_no}</strong> at{' '}
                              <span className="text-amber-700 font-medium">
                                {a.step_of_5}/5 ({a.level_name})
                              </span>
                              : Student answered{' '}
                              <strong className={a.success ? 'text-emerald-700' : 'text-rose-600'}>
                                {RESPONSE_LABELS[a.response_type]}
                              </strong>
                            </span>
                            <span className="font-mono text-[11px] text-slate-500">
                              Frustration: {a.frustration_after}% · Mastery: {a.mastery_after}%
                            </span>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>

            {/* Bottom Emerald-Bordered Hint Card */}
            <div className="sim-hint-card rounded-2xl border-2 border-emerald-500/75 neon-card-emerald p-5 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2.5">
                  <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-emerald-500 to-teal-600 flex items-center justify-center shadow-sm">
                    <Sparkles className="w-4 h-4 text-white" />
                  </div>
                  <div>
                    <h3 className="text-sm font-semibold text-slate-900">
                      {interactionMode === 'interactive' && demoState
                        ? demoState.level_info.short
                        : `Hint Level ${(activeHint?.level ?? 0) + 1} of 5`}
                    </h3>
                    <p className="text-xs text-slate-600">
                      {interactionMode === 'interactive' && demoState
                        ? demoState.level_info.desc
                        : 'Cached rule-checked assistance'}
                    </p>
                  </div>
                </div>

                {activeHint && (
                  <div className="flex flex-wrap items-center gap-1.5 text-[11px] font-mono">
                    <span className="px-2.5 py-0.5 rounded-full bg-emerald-50 text-emerald-800 border border-emerald-200 font-semibold">
                      {activeHint.compliant ? 'Compliant' : 'Violation'}
                    </span>
                    <span className="px-2.5 py-0.5 rounded-full bg-emerald-50 text-emerald-800 border border-emerald-200 font-semibold">
                      {activeHint.leakage_flag ? 'Leak Flagged' : 'No Code Leak'}
                    </span>
                    <span className="px-2.5 py-0.5 rounded-full bg-cyan-50 text-cyan-800 border border-cyan-200 font-semibold">
                      Cached 0ms
                    </span>
                  </div>
                )}
              </div>

              <div className="rounded-xl bg-slate-50 border border-emerald-200 p-3.5 text-sm text-slate-800 leading-relaxed whitespace-pre-wrap max-h-40 overflow-y-auto">
                {activeHint?.text ??
                  'Try Alone (1/5): Let the learner try independently first before revealing any hint.'}
              </div>
            </div>
          </div>
        </div>

        {/* RIGHT COLUMN (5 cols): 3 Clear Cards Connected by Animated SVG Lines */}
        <div className="lg:col-span-5 flex flex-col justify-between">
          {/* Card 1: Purple Route Card */}
          <div className="rounded-2xl border-2 border-purple-500/75 neon-card-purple p-5 space-y-3">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-3">
                <div className="w-11 h-11 rounded-xl bg-gradient-to-br from-purple-500 to-fuchsia-600 flex items-center justify-center shadow-md">
                  <ShieldCheck className="w-5 h-5 text-white" />
                </div>
                <div>
                  <h3 className="text-base font-bold text-slate-900">
                    {activeRoute === 'AI_FIRST' ? 'AI_FIRST (Instant Answer)' : 'HUMAN_FIRST (Step-by-Step)'}
                  </h3>
                  <p className="text-xs text-slate-600">
                    {activeRoute === 'AI_FIRST'
                      ? 'Jumps straight to Level 5 Full Solution without waiting'
                      : 'Waits at Level 1 (Try Alone) and escalates 1 step per mistake'}
                  </p>
                </div>
              </div>
            </div>

            <div className="flex items-center gap-2 text-xs font-mono">
              <div
                className={`flex-1 rounded-xl px-3 py-2 border font-semibold ${
                  activeRoute === 'HUMAN_FIRST'
                    ? 'bg-purple-50 border-purple-300 text-purple-900'
                    : 'bg-slate-50 border-slate-200 text-slate-400'
                }`}
              >
                <UserCheck className="w-3.5 h-3.5 inline mr-1.5 text-purple-600" />
                Try Alone First
              </div>
              <span className="text-purple-500 font-bold">&rarr;</span>
              <div
                className={`flex-1 rounded-xl px-3 py-2 border font-semibold ${
                  currentLvl > 0
                    ? 'bg-cyan-50 border-cyan-300 text-cyan-900'
                    : 'bg-slate-50 border-slate-200 text-slate-500'
                }`}
              >
                <Bot className="w-3.5 h-3.5 inline mr-1.5 text-cyan-600" />
                Help Level {currentLvl + 1}/5
              </div>
            </div>
          </div>

          {/* Glowing Connector 1 */}
          <div className="flex justify-center py-1">
            <svg width="24" height="32" viewBox="0 0 24 32" className="overflow-visible">
              <defs>
                <linearGradient id="glowLine1" x1="0%" y1="0%" x2="0%" y2="100%">
                  <stop offset="0%" stopColor="#a855f7" />
                  <stop offset="100%" stopColor="#f59e0b" />
                </linearGradient>
              </defs>
              <line x1="12" y1="0" x2="12" y2="32" stroke="rgba(15,23,42,0.12)" strokeWidth="2.5" strokeDasharray="4 4" />
              <path
                className="sim-connector-1"
                d="M12 0 L12 32"
                fill="none"
                stroke="url(#glowLine1)"
                strokeWidth="3"
                strokeLinecap="round"
              />
            </svg>
          </div>

          {/* Card 2: Amber 5-Level Ladder Card */}
          <div className="rounded-2xl border-2 border-amber-500/75 neon-card-amber p-5 space-y-3">
            <div className="flex items-center gap-3">
              <div className="w-11 h-11 rounded-xl bg-gradient-to-br from-amber-500 to-orange-600 flex items-center justify-center shadow-md">
                <Sparkles className="w-5 h-5 text-white" />
              </div>
              <div>
                <h3 className="text-base font-bold text-slate-900">5 Levels of Assistance</h3>
                <p className="text-xs text-slate-600">
                  Escalates only when stuck — stops as soon as student gets it
                </p>
              </div>
            </div>

            <div className="grid grid-cols-5 gap-1.5">
              {[
                { lvl: 0, title: '1/5', name: 'None' },
                { lvl: 1, title: '2/5', name: 'Question' },
                { lvl: 2, title: '3/5', name: 'Concept' },
                { lvl: 3, title: '4/5', name: 'Steps' },
                { lvl: 4, title: '5/5', name: 'Full Code' },
              ].map((item) => {
                const isActive = currentLvl === item.lvl;
                const isVisited = currentLvl > item.lvl;
                return (
                  <div
                    key={item.lvl}
                    className={`rounded-xl px-1.5 py-2.5 border text-center font-mono transition-all ${
                      isActive
                        ? 'sim-cap-unlocked bg-amber-100 border-amber-500 text-amber-950 shadow-sm'
                        : isVisited
                        ? 'sim-cap-unlocked bg-amber-50 border-amber-300 text-amber-800'
                        : 'bg-slate-50 border-slate-200 text-slate-500'
                    }`}
                  >
                    <div className="text-xs font-bold">{item.title}</div>
                    <div className="text-[10px] mt-0.5 truncate">{item.name}</div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Glowing Connector 2 */}
          <div className="flex justify-center py-1">
            <svg width="24" height="32" viewBox="0 0 24 32" className="overflow-visible">
              <defs>
                <linearGradient id="glowLine2" x1="0%" y1="0%" x2="0%" y2="100%">
                  <stop offset="0%" stopColor="#f59e0b" />
                  <stop offset="100%" stopColor="#10b981" />
                </linearGradient>
              </defs>
              <line x1="12" y1="0" x2="12" y2="32" stroke="rgba(15,23,42,0.12)" strokeWidth="2.5" strokeDasharray="4 4" />
              <path
                className="sim-connector-2"
                d="M12 0 L12 32"
                fill="none"
                stroke="url(#glowLine2)"
                strokeWidth="3"
                strokeLinecap="round"
              />
            </svg>
          </div>

          {/* Card 3: Emerald Mastery, Frustration & Transfer */}
          <div className="rounded-2xl border-2 border-emerald-500/75 neon-card-emerald p-5 space-y-4">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-3">
                <div className="w-11 h-11 rounded-xl bg-gradient-to-br from-emerald-500 to-teal-600 flex items-center justify-center shadow-md">
                  <Gauge className="w-5 h-5 text-white" />
                </div>
                <div>
                  <h3 className="text-base font-bold text-slate-900">Learning &amp; Frustration</h3>
                  <p className="text-xs text-slate-600">Live impact on skill and emotion</p>
                </div>
              </div>

              <div className="text-right">
                <div className="text-[11px] uppercase tracking-wider text-slate-500 font-medium">Exam Transfer Gain</div>
                <div
                  className={`text-2xl font-extrabold font-mono ${
                    transferGainVal >= 0 ? 'text-emerald-700' : 'text-rose-600'
                  }`}
                >
                  {`${transferGainVal >= 0 ? '+' : ''}${transferGainVal.toFixed(2)}%`}
                </div>
              </div>
            </div>

            <div className="space-y-3">
              <div>
                <div className="flex justify-between text-xs font-mono mb-1">
                  <span className="text-slate-700 font-medium">True / Simulated Mastery</span>
                  <span className="text-emerald-700 font-bold">{masteryVal}%</span>
                </div>
                <div className="h-2.5 rounded-full bg-slate-200 overflow-hidden">
                  <div
                    className="sim-mastery-bar h-full rounded-full bg-gradient-to-r from-emerald-500 to-cyan-500"
                    style={{ width: `${masteryVal}%` }}
                  />
                </div>
              </div>

              <div>
                <div className="flex justify-between text-xs font-mono mb-1">
                  <span className="text-slate-700 font-medium">Frustration Signal</span>
                  <span className="text-amber-700 font-bold">{frustrationVal}%</span>
                </div>
                <div className="h-2.5 rounded-full bg-slate-200 overflow-hidden">
                  <div
                    className="sim-frustration-bar h-full rounded-full bg-gradient-to-r from-amber-500 to-rose-500"
                    style={{ width: `${frustrationVal}%` }}
                  />
                </div>
              </div>

              {transferDamageVal > 0 && (
                <div className="flex flex-wrap gap-2 pt-1 text-[11px] font-mono">
                  <span className="px-2.5 py-0.5 rounded-full bg-rose-50 border border-rose-300 text-rose-700 font-semibold">
                    Over-Reliance Damage: -{transferDamageVal}%
                  </span>
                </div>
              )}
            </div>
          </div>
        </div>
      </div>

      {/* Bottom Floating Glass Control Bar */}
      <div className="fixed bottom-4 left-0 right-0 z-40 px-4 flex flex-col items-center gap-2 pointer-events-none">
        {interactionMode === 'interactive' && (
          <div className="pointer-events-auto max-w-5xl w-full flex flex-wrap items-center justify-between gap-2 px-4 py-1.5 rounded-full bg-white/95 backdrop-blur-md border border-slate-200 shadow-sm text-[11px] font-mono">
            <div className="flex items-center gap-2">
              <span className="text-slate-500 font-medium">Starting Route:</span>
              <button
                onClick={() => handleRouteToggle(false)}
                className={`px-3 py-0.5 rounded-full border transition-all font-medium ${
                  !forceAiFirst
                    ? 'bg-purple-100 border-purple-400 text-purple-900'
                    : 'bg-slate-50 border-slate-200 text-slate-600 hover:text-slate-900'
                }`}
              >
                HUMAN_FIRST (Start at 1/5 Try Alone)
              </button>
              <button
                onClick={() => handleRouteToggle(true)}
                className={`px-3 py-0.5 rounded-full border transition-all font-medium ${
                  forceAiFirst
                    ? 'bg-rose-100 border-rose-400 text-rose-900'
                    : 'bg-slate-50 border-slate-200 text-slate-600 hover:text-slate-900'
                }`}
              >
                AI_FIRST (Jump to 5/5 Full Answer)
              </button>
            </div>
            <span className="text-slate-500 hidden sm:inline">
              Stays on one question until solved or 5/5 reached
            </span>
          </div>
        )}

        <div className="pointer-events-auto max-w-5xl w-full rounded-2xl sm:rounded-full bg-white/95 backdrop-blur-md border border-slate-200 shadow-[0_12px_36px_rgba(15,23,42,0.12)] px-4 py-2.5 flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2">
            <select
              aria-label="Task Domain"
              value={domain}
              onChange={(e) => onDomainChange(e.target.value as DomainFilter)}
              className="rounded-full bg-slate-50 border border-slate-200 px-3 py-1.5 text-xs font-mono text-emerald-800 font-semibold focus:outline-none focus:border-emerald-500"
            >
              <option value="coding">Coding Only</option>
              <option value="science">Science Only</option>
            </select>

            <select
              aria-label="Simulator Family"
              value={family}
              onChange={(e) => onFamilyChange(e.target.value as 'A' | 'B' | 'C')}
              className="rounded-full bg-slate-50 border border-slate-200 px-3 py-1.5 text-xs font-mono text-cyan-800 font-semibold focus:outline-none focus:border-cyan-500"
            >
              {(config?.families ?? [{ id: 'A', name: 'Family A' }, { id: 'B', name: 'Family B' }, { id: 'C', name: 'Family C' }]).map((f) => (
                <option key={f.id} value={f.id}>
                  Family {f.id}
                </option>
              ))}
            </select>

            <select
              aria-label="Learner Profile"
              value={profile}
              onChange={(e) => onProfileChange(e.target.value)}
              className="rounded-full bg-slate-50 border border-slate-200 px-3 py-1.5 text-xs font-mono text-slate-800 font-semibold focus:outline-none focus:border-cyan-500"
            >
              {(config?.profiles ?? [{ id: 'novice', name: 'Novice' }]).map((p) => (
                <option key={p.id} value={p.id}>
                  {p.id}
                </option>
              ))}
            </select>

            <select
              aria-label="RL Policy"
              value={policy}
              onChange={(e) => onPolicyChange(e.target.value)}
              className="rounded-full bg-slate-50 border border-slate-200 px-3 py-1.5 text-xs font-mono text-purple-800 font-semibold focus:outline-none focus:border-purple-500"
            >
              {(config?.policies ?? [{ id: 'linear_q', name: 'Linear Q-Learning', kind: 'RL' as const }]).map((pol) => (
                <option key={pol.id} value={pol.id}>
                  {pol.id} ({pol.kind})
                </option>
              ))}
            </select>
          </div>

          <div className="flex flex-wrap items-center gap-2.5 ml-auto">
            {interactionMode === 'auto' && (
              <button
                onClick={handleToggleCompare}
                disabled={!autoStep || busy}
                className={`inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-full text-xs font-medium border transition-all disabled:opacity-40 ${
                  compareMode === 'ai_first'
                    ? 'bg-purple-100 border-purple-400 text-purple-900'
                    : 'bg-white border-slate-300 text-slate-700 hover:bg-slate-50'
                }`}
              >
                <GitCompare className="w-3.5 h-3.5" />
                <span>Compare AI_FIRST</span>
              </button>
            )}

            <button
              onClick={() => startNewSession()}
              disabled={busy}
              className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-full text-xs font-medium bg-white border border-slate-300 text-slate-700 hover:bg-slate-50 transition-all disabled:opacity-40"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              <span>Reset</span>
            </button>

            {interactionMode === 'auto' ? (
              <button
                onClick={handleAutoStep}
                disabled={busy || !session}
                className="inline-flex items-center gap-2 px-5 py-1.5 rounded-full text-xs sm:text-sm font-semibold bg-gradient-to-r from-cyan-500 to-blue-600 text-white shadow-md hover:brightness-105 transition-all disabled:opacity-50"
              >
                <Play className="w-3.5 h-3.5 fill-current" />
                <span>{autoStep?.done ? 'New Episode →' : 'Auto Step →'}</span>
              </button>
            ) : (
              demoState?.can_advance && (
                <button
                  onClick={handleNextQuestion}
                  disabled={busy}
                  className="inline-flex items-center gap-2 px-5 py-1.5 rounded-full text-xs sm:text-sm font-semibold bg-gradient-to-r from-emerald-500 to-teal-600 text-white shadow-md hover:brightness-105 transition-all"
                >
                  <span>Next Question →</span>
                </button>
              )
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
