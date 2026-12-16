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

  // Auto simulator mode state
  const [autoStep, setAutoStep] = useState<SimStepResponse | null>(null);
  const [compareData, setCompareData] = useState<SimCompareResponse | null>(null);
  const [compareMode, setCompareMode] = useState<'active' | 'ai_first'>('active');

  const [forceAiFirst, setForceAiFirst] = useState<boolean>(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [timelineKey, setTimelineKey] = useState(0);

  const startNewSession = async (
    nextFamily = family,
    nextProfile = profile,
    nextPolicy = policy,
    nextDomain = domain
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

  useEffect(() => {
    startNewSession(family, profile, policy, domain);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [family, profile, policy, domain]);

  // Trigger Anime.js choreography when state changes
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
      {/* Quick Demo Cases & Mode Switcher */}
      <div className="rounded-2xl border border-white/10 bg-zinc-950/80 backdrop-blur-md p-3.5 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2 px-1">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-xs font-semibold text-zinc-200">Quick Demo Cases</span>
            <span className="text-xs text-zinc-400">
              — Stay on ONE question until the student answers <strong className="text-emerald-300">Full Correct</strong> or reaches <strong className="text-amber-300">Level 5 of 5</strong>
            </span>
          </div>

          <div className="flex items-center gap-1 p-0.5 rounded-full bg-zinc-900 border border-white/10 text-[11px] font-mono">
            <button
              onClick={() => setInteractionMode('interactive')}
              className={`px-3 py-1 rounded-full transition-all ${
                interactionMode === 'interactive'
                  ? 'bg-gradient-to-r from-cyan-500 to-blue-600 text-zinc-950 font-semibold'
                  : 'text-zinc-400 hover:text-zinc-200'
              }`}
            >
              Interactive Demo
            </button>
            <button
              onClick={() => setInteractionMode('auto')}
              className={`px-3 py-1 rounded-full transition-all ${
                interactionMode === 'auto'
                  ? 'bg-purple-500 text-white font-semibold'
                  : 'text-zinc-400 hover:text-zinc-200'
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
                    ? 'bg-cyan-500/15 border-cyan-400/70 shadow-[0_0_16px_rgba(34,211,238,0.2)]'
                    : 'bg-zinc-900/75 border-white/10 hover:border-white/25 hover:bg-zinc-900'
                }`}
              >
                <div className={`text-xs font-semibold ${isSelected ? 'text-cyan-300' : 'text-zinc-200'}`}>
                  {p.label}
                </div>
                <div className="text-[11px] text-zinc-400 mt-0.5 leading-snug">{p.sub}</div>
              </button>
            );
          })}
        </div>
      </div>

      {/* Clear 5-Level Assistance Ladder Header Strip (Interactive Mode) */}
      {interactionMode === 'interactive' && demoState && (
        <div className="rounded-2xl border border-white/10 bg-zinc-950/75 backdrop-blur-md px-4 py-3 space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <div className="flex items-center gap-2 font-mono">
              <Lock className="w-3.5 h-3.5 text-cyan-400" />
              <span className="text-cyan-300 font-semibold">
                Locked to Question #{demoState.question_number}
              </span>
              <span className="text-zinc-500">·</span>
              <span className="text-zinc-400">
                {demoState.completed
                  ? demoState.solved
                    ? 'Solved! Ready for Next Question.'
                    : 'Reached 5th Level of Assistance! Ready for Next Question.'
                  : 'Cannot switch questions until Full Correct or Step 5 of 5.'}
              </span>
            </div>
            <span className="text-xs font-mono text-amber-300 font-semibold">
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
                      ? 'bg-amber-500/20 border-amber-400 text-amber-200 shadow-[0_0_16px_rgba(245,158,11,0.3)]'
                      : isPassed
                      ? 'bg-emerald-500/10 border-emerald-500/35 text-emerald-300'
                      : 'bg-zinc-900/70 border-white/10 text-zinc-500'
                  }`}
                >
                  <div className="font-mono font-bold text-[11px]">{item.short}</div>
                  <div className="text-[10px] opacity-85 mt-0.5 leading-tight">{item.desc}</div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-200 flex items-center justify-between">
          <span>{error}</span>
          <button
            onClick={() => startNewSession()}
            className="text-xs font-mono px-3 py-1 rounded-full bg-rose-500/20 hover:bg-rose-500/30"
          >
            Retry
          </button>
        </div>
      )}

      {/* Split-Stage Theatre */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
        {/* LEFT COLUMN (7 cols): Single Locked Question + Student Response Buttons + Clear Hint Card */}
        <div className="lg:col-span-7 flex flex-col">
          <div className="rounded-2xl border-2 border-cyan-400/80 neon-card-cyan p-6 flex-1 flex flex-col justify-between space-y-4">
            <div className="space-y-4">
              {/* Header */}
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex items-center gap-3">
                  <div className="w-11 h-11 rounded-xl bg-gradient-to-br from-cyan-400 to-blue-600 flex items-center justify-center shadow-[0_0_20px_rgba(34,211,238,0.45)]">
                    {activeTask?.domain === 'science' ? (
                      <FlaskConical className="w-5 h-5 text-zinc-950" />
                    ) : (
                      <Code2 className="w-5 h-5 text-zinc-950" />
                    )}
                  </div>
                  <div>
                    <h2 className="text-lg font-bold text-white">
                      {interactionMode === 'auto'
                        ? `Question #${displayedAuto?.step ?? 1}`
                        : `Question #${demoState?.question_number ?? 1} (Stays Fixed)`}
                    </h2>
                    <p className="text-xs text-zinc-400">
                      Domain: <strong className="text-cyan-300">{activeTask?.domain ?? domain}</strong> · Pre-Exam Baseline{' '}
                      <strong className="text-zinc-200">{demoState?.state.pre_transfer ?? session?.pre_transfer ?? '—'}%</strong>
                    </p>
                  </div>
                </div>

                {interactionMode === 'interactive' && demoState && (
                  <span
                    className={`text-xs font-mono px-3 py-1 rounded-full border ${
                      demoState.completed
                        ? demoState.solved
                          ? 'bg-emerald-500/20 border-emerald-400 text-emerald-300'
                          : 'bg-amber-500/20 border-amber-400 text-amber-300'
                        : 'bg-cyan-500/15 border-cyan-400/40 text-cyan-300'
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
              <div className="rounded-xl bg-zinc-950/90 border border-white/10 p-4 space-y-2">
                <div className="text-[11px] uppercase tracking-wider font-mono text-zinc-400">
                  Problem Given to Student
                </div>
                <p className="text-sm text-zinc-100 whitespace-pre-wrap leading-relaxed max-h-40 overflow-y-auto pr-1">
                  {activeTask?.prompt || 'Click Auto Step -> to begin.'}
                </p>
                {activeTask?.code_snippet && (
                  <pre className="text-xs font-mono text-zinc-300 bg-black/70 border border-white/5 rounded-lg p-3 overflow-x-auto">
                    {activeTask.code_snippet}
                  </pre>
                )}
              </div>

              {/* Student Answer Choices (Interactive Mode) */}
              {interactionMode === 'interactive' && demoState && (
                <div className="rounded-xl bg-cyan-950/20 border-2 border-cyan-500/40 p-4 space-y-3">
                  {!demoState.completed ? (
                    <>
                      <div className="text-xs font-semibold text-white">
                        Now choose what type of answer the student gives at{' '}
                        <span className="text-amber-300">{demoState.level_info.short}</span>:
                      </div>

                      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
                        <button
                          disabled={busy}
                          onClick={() => handleInteractiveAnswer('clueless')}
                          className="rounded-xl p-2.5 border border-zinc-600/60 bg-zinc-900/90 hover:border-rose-400/70 hover:bg-rose-950/30 text-left transition-all disabled:opacity-50"
                        >
                          <div className="flex items-center gap-1.5 text-xs font-semibold text-zinc-200">
                            <HelpCircle className="w-3.5 h-3.5 text-zinc-400" />
                            <span>Clueless</span>
                          </div>
                          <div className="text-[10px] text-rose-300 mt-1">
                            Frustration +25% · Next hint
                          </div>
                        </button>

                        <button
                          disabled={busy}
                          onClick={() => handleInteractiveAnswer('fully_wrong')}
                          className="rounded-xl p-2.5 border border-rose-500/40 bg-rose-950/20 hover:border-rose-400 hover:bg-rose-950/40 text-left transition-all disabled:opacity-50"
                        >
                          <div className="flex items-center gap-1.5 text-xs font-semibold text-rose-300">
                            <XCircle className="w-3.5 h-3.5" />
                            <span>Fully Wrong</span>
                          </div>
                          <div className="text-[10px] text-rose-300 mt-1">
                            Frustration +18% · Next hint
                          </div>
                        </button>

                        <button
                          disabled={busy}
                          onClick={() => handleInteractiveAnswer('partially_correct')}
                          className="rounded-xl p-2.5 border border-amber-500/40 bg-amber-950/20 hover:border-amber-400 hover:bg-amber-950/40 text-left transition-all disabled:opacity-50"
                        >
                          <div className="flex items-center gap-1.5 text-xs font-semibold text-amber-300">
                            <AlertTriangle className="w-3.5 h-3.5" />
                            <span>Partially Correct</span>
                          </div>
                          <div className="text-[10px] text-amber-300 mt-1">
                            Frustration +9% · Next hint
                          </div>
                        </button>

                        <button
                          disabled={busy}
                          onClick={() => handleInteractiveAnswer('full_correct')}
                          className="rounded-xl p-2.5 border border-emerald-500/50 bg-emerald-950/25 hover:border-emerald-400 hover:bg-emerald-950/45 text-left transition-all disabled:opacity-50"
                        >
                          <div className="flex items-center gap-1.5 text-xs font-semibold text-emerald-300">
                            <CheckCircle2 className="w-3.5 h-3.5" />
                            <span>Full Correct</span>
                          </div>
                          <div className="text-[10px] text-emerald-300 mt-1">
                            Solved! Calms −25% · Unlocks Next
                          </div>
                        </button>
                      </div>
                    </>
                  ) : (
                    <div className="flex flex-wrap items-center justify-between gap-3">
                      <div className="space-y-1">
                        <div className="text-sm font-bold text-white flex items-center gap-2">
                          <CheckCircle2 className="w-4 h-4 text-emerald-400" />
                          <span>
                            {demoState.solved
                              ? `Student got the Full Correct answer at ${demoState.level_info.short}!`
                              : 'Reached the 5th Level of Assistance (Full Solution)!'}
                          </span>
                        </div>
                        <p className="text-xs text-zinc-300">
                          Question is now complete. Click <strong className="text-cyan-300">Next Question &rarr;</strong> to move on.
                        </p>
                      </div>
                      <button
                        onClick={handleNextQuestion}
                        disabled={busy}
                        className="inline-flex items-center gap-2 px-5 py-2.5 rounded-full text-xs sm:text-sm font-semibold bg-gradient-to-r from-cyan-400 to-blue-600 text-zinc-950 shadow-[0_0_24px_rgba(34,211,238,0.45)] hover:brightness-110 transition-all"
                      >
                        <span>Next Question &rarr;</span>
                      </button>
                    </div>
                  )}

                  {/* Plain-English Attempt Timeline on This Question */}
                  {demoState.attempts.length > 0 && (
                    <div className="pt-2 border-t border-white/10 space-y-1.5">
                      <div className="text-[10px] uppercase tracking-wider font-mono text-zinc-400">
                        Attempts on Question #{demoState.question_number}
                      </div>
                      <div className="space-y-1 max-h-28 overflow-y-auto pr-1">
                        {demoState.attempts.map((a) => (
                          <div
                            key={a.attempt_no}
                            className="flex flex-wrap items-center justify-between gap-2 text-xs bg-zinc-950/75 border border-white/5 rounded-lg px-3 py-1.5"
                          >
                            <span className="text-zinc-200">
                              <strong>Attempt {a.attempt_no}</strong> at{' '}
                              <span className="text-amber-300">
                                {a.step_of_5}/5 ({a.level_name})
                              </span>
                              : Student answered{' '}
                              <strong className={a.success ? 'text-emerald-400' : 'text-rose-300'}>
                                {RESPONSE_LABELS[a.response_type]}
                              </strong>
                            </span>
                            <span className="font-mono text-[11px] text-zinc-400">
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

            {/* Bottom Emerald-Bordered Hint Card — Plain-English Explanation of Current Level */}
            <div className="sim-hint-card rounded-2xl border-2 border-emerald-500/80 neon-card-emerald p-5 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2.5">
                  <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-emerald-400 to-teal-600 flex items-center justify-center">
                    <Sparkles className="w-4 h-4 text-zinc-950" />
                  </div>
                  <div>
                    <h3 className="text-sm font-semibold text-white">
                      {interactionMode === 'interactive' && demoState
                        ? demoState.level_info.short
                        : `Hint Level ${(activeHint?.level ?? 0) + 1} of 5`}
                    </h3>
                    <p className="text-xs text-zinc-400">
                      {interactionMode === 'interactive' && demoState
                        ? demoState.level_info.desc
                        : 'Cached rule-checked assistance'}
                    </p>
                  </div>
                </div>

                {activeHint && (
                  <div className="flex flex-wrap items-center gap-1.5 text-[11px] font-mono">
                    <span className="px-2.5 py-0.5 rounded-full bg-emerald-500/15 text-emerald-300 border border-emerald-500/40">
                      {activeHint.compliant ? 'Compliant' : 'Violation'}
                    </span>
                    <span className="px-2.5 py-0.5 rounded-full bg-emerald-500/15 text-emerald-300 border border-emerald-500/40">
                      {activeHint.leakage_flag ? 'Leak Flagged' : 'No Code Leak'}
                    </span>
                    <span className="px-2.5 py-0.5 rounded-full bg-cyan-500/15 text-cyan-300 border border-cyan-500/40">
                      Cached 0ms
                    </span>
                  </div>
                )}
              </div>

              <div className="rounded-xl bg-black/60 border border-emerald-500/20 p-3.5 text-sm text-zinc-100 leading-relaxed whitespace-pre-wrap max-h-40 overflow-y-auto">
                {activeHint?.text ??
                  'Try Alone (1/5): Let the learner try independently first before revealing any hint.'}
              </div>
            </div>
          </div>
        </div>

        {/* RIGHT COLUMN (5 cols): 3 Clear Cards Connected by Animated SVG Lines */}
        <div className="lg:col-span-5 flex flex-col justify-between">
          {/* Card 1: Purple Route Card */}
          <div className="rounded-2xl border-2 border-purple-500/80 neon-card-purple p-5 space-y-3">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-3">
                <div className="w-11 h-11 rounded-xl bg-gradient-to-br from-purple-400 to-fuchsia-600 flex items-center justify-center shadow-[0_0_20px_rgba(168,85,247,0.45)]">
                  <ShieldCheck className="w-5 h-5 text-zinc-950" />
                </div>
                <div>
                  <h3 className="text-base font-bold text-white">
                    {activeRoute === 'AI_FIRST' ? 'AI_FIRST (Instant Answer)' : 'HUMAN_FIRST (Step-by-Step)'}
                  </h3>
                  <p className="text-xs text-zinc-400">
                    {activeRoute === 'AI_FIRST'
                      ? 'Jumps straight to Level 5 Full Solution without waiting'
                      : 'Waits at Level 1 (Try Alone) and escalates 1 step per mistake'}
                  </p>
                </div>
              </div>
            </div>

            <div className="flex items-center gap-2 text-xs font-mono">
              <div
                className={`flex-1 rounded-xl px-3 py-2 border ${
                  activeRoute === 'HUMAN_FIRST'
                    ? 'bg-purple-500/20 border-purple-400/60 text-white'
                    : 'bg-zinc-900/70 border-white/10 text-zinc-500'
                }`}
              >
                <UserCheck className="w-3.5 h-3.5 inline mr-1.5 text-purple-300" />
                Try Alone First
              </div>
              <span className="text-purple-400">&rarr;</span>
              <div
                className={`flex-1 rounded-xl px-3 py-2 border ${
                  currentLvl > 0
                    ? 'bg-cyan-500/20 border-cyan-400/60 text-white'
                    : 'bg-zinc-900/70 border-white/10 text-zinc-400'
                }`}
              >
                <Bot className="w-3.5 h-3.5 inline mr-1.5 text-cyan-300" />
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
              <line x1="12" y1="0" x2="12" y2="32" stroke="rgba(255,255,255,0.08)" strokeWidth="2.5" strokeDasharray="4 4" />
              <path
                className="sim-connector-1"
                d="M12 0 L12 32"
                fill="none"
                stroke="url(#glowLine1)"
                strokeWidth="3"
                strokeLinecap="round"
                style={{ filter: 'drop-shadow(0 0 6px rgba(168,85,247,0.85))' }}
              />
            </svg>
          </div>

          {/* Card 2: Amber 5-Level Ladder Card */}
          <div className="rounded-2xl border-2 border-amber-500/80 neon-card-amber p-5 space-y-3">
            <div className="flex items-center gap-3">
              <div className="w-11 h-11 rounded-xl bg-gradient-to-br from-amber-400 to-orange-600 flex items-center justify-center shadow-[0_0_20px_rgba(245,158,11,0.45)]">
                <Sparkles className="w-5 h-5 text-zinc-950" />
              </div>
              <div>
                <h3 className="text-base font-bold text-white">5 Levels of Assistance</h3>
                <p className="text-xs text-zinc-400">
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
                        ? 'sim-cap-unlocked bg-amber-500/25 border-amber-400 text-amber-200 shadow-[0_0_16px_rgba(245,158,11,0.45)]'
                        : isVisited
                        ? 'sim-cap-unlocked bg-amber-500/10 border-amber-500/35 text-amber-300'
                        : 'bg-zinc-900/80 border-white/10 text-zinc-500'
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
              <line x1="12" y1="0" x2="12" y2="32" stroke="rgba(255,255,255,0.08)" strokeWidth="2.5" strokeDasharray="4 4" />
              <path
                className="sim-connector-2"
                d="M12 0 L12 32"
                fill="none"
                stroke="url(#glowLine2)"
                strokeWidth="3"
                strokeLinecap="round"
                style={{ filter: 'drop-shadow(0 0 6px rgba(16,185,129,0.85))' }}
              />
            </svg>
          </div>

          {/* Card 3: Emerald Mastery, Frustration & Transfer */}
          <div className="rounded-2xl border-2 border-emerald-500/80 neon-card-emerald p-5 space-y-4">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-3">
                <div className="w-11 h-11 rounded-xl bg-gradient-to-br from-emerald-400 to-teal-600 flex items-center justify-center shadow-[0_0_20px_rgba(16,185,129,0.45)]">
                  <Gauge className="w-5 h-5 text-zinc-950" />
                </div>
                <div>
                  <h3 className="text-base font-bold text-white">Learning &amp; Frustration</h3>
                  <p className="text-xs text-zinc-400">Live impact on skill and emotion</p>
                </div>
              </div>

              <div className="text-right">
                <div className="text-[11px] uppercase tracking-wider text-zinc-400">Exam Transfer Gain</div>
                <div
                  className={`text-2xl font-extrabold font-mono ${
                    transferGainVal >= 0 ? 'text-emerald-400' : 'text-rose-400'
                  }`}
                >
                  {`${transferGainVal >= 0 ? '+' : ''}${transferGainVal.toFixed(2)}%`}
                </div>
              </div>
            </div>

            <div className="space-y-3">
              <div>
                <div className="flex justify-between text-xs font-mono mb-1">
                  <span className="text-zinc-300">True / Simulated Mastery</span>
                  <span className="text-emerald-300">{masteryVal}%</span>
                </div>
                <div className="h-2.5 rounded-full bg-zinc-900 overflow-hidden border border-white/5">
                  <div
                    className="sim-mastery-bar h-full rounded-full bg-gradient-to-r from-emerald-400 to-cyan-400 shadow-[0_0_12px_rgba(16,185,129,0.7)]"
                    style={{ width: `${masteryVal}%` }}
                  />
                </div>
              </div>

              <div>
                <div className="flex justify-between text-xs font-mono mb-1">
                  <span className="text-zinc-300">Frustration Signal</span>
                  <span className="text-amber-300 font-bold">{frustrationVal}%</span>
                </div>
                <div className="h-2.5 rounded-full bg-zinc-900 overflow-hidden border border-white/5">
                  <div
                    className="sim-frustration-bar h-full rounded-full bg-gradient-to-r from-amber-400 to-rose-500 shadow-[0_0_12px_rgba(245,158,11,0.65)]"
                    style={{ width: `${frustrationVal}%` }}
                  />
                </div>
              </div>

              {transferDamageVal > 0 && (
                <div className="flex flex-wrap gap-2 pt-1 text-[11px] font-mono">
                  <span className="px-2.5 py-0.5 rounded-full bg-rose-500/15 border border-rose-500/40 text-rose-300">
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
          <div className="pointer-events-auto max-w-5xl w-full flex flex-wrap items-center justify-between gap-2 px-4 py-1.5 rounded-full bg-zinc-950/85 backdrop-blur-md border border-white/10 text-[11px] font-mono">
            <div className="flex items-center gap-2">
              <span className="text-zinc-400">Starting Route:</span>
              <button
                onClick={() => handleRouteToggle(false)}
                className={`px-3 py-0.5 rounded-full border transition-all ${
                  !forceAiFirst
                    ? 'bg-purple-500/25 border-purple-400 text-purple-200'
                    : 'bg-zinc-900 border-white/10 text-zinc-400 hover:text-zinc-200'
                }`}
              >
                HUMAN_FIRST (Start at 1/5 Try Alone)
              </button>
              <button
                onClick={() => handleRouteToggle(true)}
                className={`px-3 py-0.5 rounded-full border transition-all ${
                  forceAiFirst
                    ? 'bg-rose-500/25 border-rose-400 text-rose-200'
                    : 'bg-zinc-900 border-white/10 text-zinc-400 hover:text-zinc-200'
                }`}
              >
                AI_FIRST (Jump to 5/5 Full Answer)
              </button>
            </div>
            <span className="text-zinc-500 hidden sm:inline">
              Stays on one question until solved or 5/5 reached
            </span>
          </div>
        )}

        <div className="pointer-events-auto max-w-5xl w-full rounded-2xl sm:rounded-full bg-zinc-950/85 backdrop-blur-md border border-white/15 shadow-[0_16px_48px_rgba(0,0,0,0.85)] px-4 py-2.5 flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2">
            <select
              aria-label="Task Domain"
              value={domain}
              onChange={(e) => onDomainChange(e.target.value as DomainFilter)}
              className="rounded-full bg-zinc-900 border border-white/10 px-3 py-1.5 text-xs font-mono text-emerald-300 focus:outline-none focus:border-emerald-400"
            >
              <option value="coding">Coding Only</option>
              <option value="science">Science Only</option>
            </select>

            <select
              aria-label="Simulator Family"
              value={family}
              onChange={(e) => onFamilyChange(e.target.value as 'A' | 'B' | 'C')}
              className="rounded-full bg-zinc-900 border border-white/10 px-3 py-1.5 text-xs font-mono text-cyan-300 focus:outline-none focus:border-cyan-400"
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
              className="rounded-full bg-zinc-900 border border-white/10 px-3 py-1.5 text-xs font-mono text-zinc-200 focus:outline-none focus:border-cyan-400"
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
              className="rounded-full bg-zinc-900 border border-white/10 px-3 py-1.5 text-xs font-mono text-purple-300 focus:outline-none focus:border-purple-400"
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
                    ? 'bg-purple-500/25 border-purple-400 text-purple-200'
                    : 'bg-zinc-900 border-white/15 text-zinc-300 hover:bg-zinc-800'
                }`}
              >
                <GitCompare className="w-3.5 h-3.5" />
                <span>Compare AI_FIRST</span>
              </button>
            )}

            <button
              onClick={() => startNewSession()}
              disabled={busy}
              className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-full text-xs font-medium bg-zinc-900 border border-white/15 text-zinc-300 hover:bg-zinc-800 transition-all disabled:opacity-40"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              <span>Reset</span>
            </button>

            {interactionMode === 'auto' ? (
              <button
                onClick={handleAutoStep}
                disabled={busy || !session}
                className="inline-flex items-center gap-2 px-5 py-1.5 rounded-full text-xs sm:text-sm font-semibold bg-gradient-to-r from-cyan-400 to-blue-600 text-zinc-950 shadow-[0_0_22px_rgba(34,211,238,0.45)] hover:brightness-110 transition-all disabled:opacity-50"
              >
                <Play className="w-3.5 h-3.5 fill-current" />
                <span>{autoStep?.done ? 'New Episode →' : 'Auto Step →'}</span>
              </button>
            ) : (
              demoState?.can_advance && (
                <button
                  onClick={handleNextQuestion}
                  disabled={busy}
                  className="inline-flex items-center gap-2 px-5 py-1.5 rounded-full text-xs sm:text-sm font-semibold bg-gradient-to-r from-emerald-400 to-teal-500 text-zinc-950 shadow-[0_0_22px_rgba(16,185,129,0.45)] hover:brightness-110 transition-all"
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
