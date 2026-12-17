import React, { useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  Bot,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  ChevronUp,
  Code2,
  Eye,
  EyeOff,
  FlaskConical,
  Lock,
  PanelRightClose,
  PanelRightOpen,
  Pause,
  Play,
  Plus,
  Send,
  Settings2,
  Sparkles,
  User,
} from 'lucide-react';
import {
  AppConfig,
  SuggestedTaskItem,
  TutorScenario,
  TutorSessionState,
} from '../types';

interface InteractiveTutorViewProps {
  config: AppConfig | null;
}

type InspectorTab = 'decision' | 'knowledge' | 'hint_pipeline' | 'reward' | 'transfer';

export const InteractiveTutorView: React.FC<InteractiveTutorViewProps> = ({ config }) => {
  // Left Sidebar Config
  const [family, setFamily] = useState<'A' | 'B' | 'C'>('A');
  const [profile, setProfile] = useState<string>('novice');
  const [policy, setPolicy] = useState<string>('rule_adaptive');
  const [mode, setMode] = useState<'roleplay' | 'auto' | 'replay'>('roleplay');
  const [compareFamilies, setCompareFamilies] = useState<boolean>(false);
  const [seed, setSeed] = useState<number>(42);
  const [sessionLength, setSessionLength] = useState<number>(4);
  const [trainEpisodes, setTrainEpisodes] = useState<number>(300);
  const [transferRepeats, setTransferRepeats] = useState<number>(20);
  const [freezePolicy, setFreezePolicy] = useState<boolean>(true);
  const [showAdvanced, setShowAdvanced] = useState<boolean>(false);

  // Scenario Library
  const [scenarios, setScenarios] = useState<TutorScenario[]>([]);
  const [selectedScenarioId, setSelectedScenarioId] = useState<string>('');

  // Session & Composer State
  const [session, setSession] = useState<TutorSessionState | null>(null);
  const [selectedEventId, setSelectedEventId] = useState<string>('');
  const [questionInput, setQuestionInput] = useState<string>('');
  const [answerInput, setAnswerInput] = useState<string>('');
  const [scienceLabel, setScienceLabel] = useState<string>('SUPPORT');
  const [customNotice, setCustomNotice] = useState<{
    reason: string;
    suggestions: SuggestedTaskItem[];
  } | null>(null);
  const [statusHintNote, setStatusHintNote] = useState<string | null>(null);
  const [busy, setBusy] = useState<boolean>(false);
  const [autoPlay, setAutoPlay] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  // Right Research Insights Drawer
  const [drawerOpen, setDrawerOpen] = useState<boolean>(true);
  const [inspectorTab, setInspectorTab] = useState<InspectorTab>('decision');
  const [showPrivateDiag, setShowPrivateDiag] = useState<boolean>(false);
  const [showFullMatrix, setShowFullMatrix] = useState<boolean>(false);
  const [showPostTaskArchive, setShowPostTaskArchive] = useState<boolean>(false);

  const chatEndRef = useRef<HTMLDivElement>(null);
  const answerRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    fetch('/api/tutor/scenarios')
      .then((r) => r.json())
      .then((d) => setScenarios(d.scenarios ?? []))
      .catch(() => {});
  }, []);

  const startNewSession = async (overrides?: Partial<{
    family: 'A' | 'B' | 'C';
    profile: string;
    policy: string;
    mode: 'roleplay' | 'auto' | 'replay';
    seed: number;
    sessionLength: number;
    task_id: string | null;
    operation: string | null;
    replay_level: number | null;
    compare_families: boolean;
  }>) => {
    setBusy(true);
    setAutoPlay(false);
    setError(null);
    setCustomNotice(null);
    setShowPostTaskArchive(false);
    try {
      const res = await fetch('/api/tutor/start', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          family: overrides?.family ?? family,
          profile: overrides?.profile ?? profile,
          policy: overrides?.policy ?? policy,
          mode: overrides?.mode ?? mode,
          seed: overrides?.seed ?? seed,
          session_length: overrides?.sessionLength ?? sessionLength,
          train_episodes: trainEpisodes,
          transfer_repeats: transferRepeats,
          freeze_policy: freezePolicy,
          task_id: overrides?.task_id ?? null,
          operation: overrides?.operation ?? null,
          replay_level: overrides?.replay_level ?? null,
          compare_families: overrides?.compare_families ?? compareFamilies,
        }),
      });
      if (!res.ok) throw new Error(await res.text());
      const data: TutorSessionState = await res.json();
      setSession(data);
      setSelectedEventId(data.active_event_id);
      setQuestionInput('');
      setAnswerInput('');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to start tutor session');
    } finally {
      setBusy(false);
    }
  };

  useEffect(() => {
    startNewSession({ task_id: null });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [session?.messages.length, customNotice]);

  useEffect(() => {
    if (session?.waiting_for_student_answer) {
      answerRef.current?.focus();
    }
  }, [session?.waiting_for_student_answer]);

  const handleSelectScenario = (scId: string) => {
    setSelectedScenarioId(scId);
    const sc = scenarios.find((s) => s.id === scId);
    if (!sc) return;
    setFamily(sc.family);
    setProfile(sc.profile);
    setPolicy(sc.policy);
    setMode(sc.mode);
    setSeed(sc.seed);
    if (sc.session_length) setSessionLength(sc.session_length);
    if (sc.compare_families !== undefined) setCompareFamilies(sc.compare_families);
    startNewSession({
      family: sc.family,
      profile: sc.profile,
      policy: sc.policy,
      mode: sc.mode,
      seed: sc.seed,
      sessionLength: sc.session_length ?? sessionLength,
      task_id: sc.task_id,
      operation: sc.operation,
      replay_level: sc.replay_level ?? null,
      compare_families: sc.compare_families ?? compareFamilies,
    });
  };

  const handleAskQuestion = async (overrideText?: string, explicitTaskId?: string) => {
    if (!session || busy) return;
    const text = (overrideText ?? questionInput).trim();
    if (!text) return;
    setBusy(true);
    setError(null);
    setCustomNotice(null);
    setStatusHintNote('Matching task and computing policy route...');
    try {
      const res = await fetch('/api/tutor/ask', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          session_id: session.session_id,
          question_text: text,
          task_id: explicitTaskId ?? null,
        }),
      });
      if (!res.ok) throw new Error(await res.text());
      const data = await res.json();
      if (!data.question_accepted && data.question_mode === 'MODE_B_CUSTOM_QUESTION') {
        setCustomNotice({
          reason: data.reason,
          suggestions: data.suggested_tasks ?? [],
        });
      } else if (data.tutor_state) {
        setSession(data.tutor_state);
        setSelectedEventId(data.tutor_state.active_event_id);
        setQuestionInput('');
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Question failed');
    } finally {
      setStatusHintNote(null);
      setBusy(false);
    }
  };

  const handleNextStep = async (submitPayload?: {
    student_answer?: string;
    user_label?: string;
    self_outcome?: string;
  }) => {
    if (!session || busy) return;
    // Prevent duplicate Next Step while waiting for mandatory student input
    if (session.next_step_disabled && !submitPayload) return;
    setBusy(true);
    setError(null);
    setStatusHintNote(
      session.state === 'AWAITING_INDEPENDENT_ATTEMPT' || session.state === 'AWAITING_ASSISTED_ATTEMPT'
        ? 'Retrieving validated guidance & updating KnowledgeEstimator...'
        : 'Advancing session...'
    );
    try {
      const res = await fetch('/api/tutor/next', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          session_id: session.session_id,
          student_answer: submitPayload?.student_answer ?? null,
          user_label: submitPayload?.user_label ?? null,
          self_outcome: submitPayload?.self_outcome ?? null,
        }),
      });
      if (!res.ok) throw new Error(await res.text());
      const nextState: TutorSessionState = await res.json();
      setSession(nextState);
      setSelectedEventId(nextState.active_event_id);
      if (submitPayload) {
        setAnswerInput('');
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Step failed');
      setAutoPlay(false);
    } finally {
      setStatusHintNote(null);
      setBusy(false);
    }
  };

  // Optional auto-playback ONLY in Automated Simulator mode
  useEffect(() => {
    if (!autoPlay || !session || session.mode !== 'auto' || busy) return;
    if (session.state === 'SESSION_COMPLETED' || session.state === 'AWAITING_QUESTION') {
      setAutoPlay(false);
      return;
    }
    const timer = setTimeout(() => {
      handleNextStep();
    }, 950);
    return () => clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [autoPlay, session?.state, session?.messages.length, busy]);

  const recordedPolicies = (config?.policies ?? []).filter((p) => p.recorded_in_benchmark !== false);
  const otherPolicies = (config?.policies ?? []).filter((p) => p.recorded_in_benchmark === false);

  const activeSnap =
    session?.snapshots[selectedEventId] ||
    (session ? session.snapshots[session.active_event_id] : null) ||
    null;

  return (
    <div className="pt-20 pb-4 px-3 sm:px-5 max-w-[1440px] mx-auto">
      <div className="flex flex-col lg:flex-row gap-4 lg:h-[calc(100vh-6rem)]">
        {/* LEFT SIDEBAR: 256px Configuration & Scenario Library */}
        <aside className="w-full lg:w-[260px] shrink-0 rounded-2xl border border-slate-200 bg-white/95 shadow-xs p-3.5 flex flex-col gap-3.5 lg:overflow-y-auto">
          <div className="flex items-center justify-between gap-2">
            <span className="text-xs font-bold uppercase tracking-wider text-slate-500">
              Tutor Setup
            </span>
            <button
              onClick={() => startNewSession({ task_id: null })}
              disabled={busy}
              className="inline-flex items-center gap-1 px-3 py-1.5 rounded-full bg-gradient-to-r from-cyan-500 to-blue-600 text-white text-xs font-semibold shadow-sm hover:brightness-105 disabled:opacity-50"
            >
              <Plus className="w-3.5 h-3.5" />
              <span>New Session</span>
            </button>
          </div>

          {/* A. Simulator Family */}
          <div className="space-y-1.5">
            <label className="text-[11px] font-semibold text-slate-700 block">
              Simulator Family
            </label>
            <div className="grid grid-cols-3 gap-1">
              {(['A', 'B', 'C'] as const).map((fam) => (
                <button
                  key={fam}
                  onClick={() => {
                    setFamily(fam);
                    startNewSession({ family: fam, task_id: session?.current_task?.task_id ?? null });
                  }}
                  className={`py-1.5 rounded-lg text-xs font-mono font-semibold border transition-all ${
                    family === fam
                      ? 'bg-cyan-50 border-cyan-500 text-cyan-900'
                      : 'bg-slate-50 border-slate-200 text-slate-600 hover:bg-slate-100'
                  }`}
                >
                  Fam {fam}
                </button>
              ))}
            </div>
            <p className="text-[11px] text-slate-500 leading-snug">
              {family === 'A'
                ? 'Assistance-sensitive transfer damage.'
                : family === 'B'
                ? 'No direct transfer penalty from hints.'
                : 'Practice mastery growth & forgetting decay.'}
            </p>
            <label className="flex items-center gap-2 text-[11px] text-slate-700 cursor-pointer pt-0.5">
              <input
                type="checkbox"
                checked={compareFamilies}
                onChange={(e) => {
                  const next = e.target.checked;
                  setCompareFamilies(next);
                  startNewSession({ compare_families: next, task_id: session?.current_task?.task_id ?? null });
                }}
                className="rounded border-slate-300 text-cyan-600"
              />
              <span>Compare all 3 families</span>
            </label>
          </div>

          {/* B. Learner Profile */}
          <div className="space-y-1">
            <label className="text-[11px] font-semibold text-slate-700 block">
              Learner Profile (sim/base.py)
            </label>
            <select
              aria-label="Learner Profile"
              value={profile}
              onChange={(e) => {
                setProfile(e.target.value);
                startNewSession({ profile: e.target.value, task_id: session?.current_task?.task_id ?? null });
              }}
              className="w-full rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs font-medium text-slate-800"
            >
              {(config?.profiles ?? []).map((p) => (
                <option key={p.id} value={p.id}>
                  {p.name} (M:{p.mastery} D:{p.dependence})
                </option>
              ))}
            </select>
          </div>

          {/* C. Routing Policy */}
          <div className="space-y-1">
            <label className="text-[11px] font-semibold text-slate-700 block">
              Routing Policy (rl/registry.py)
            </label>
            <select
              aria-label="Routing Policy"
              value={policy}
              onChange={(e) => {
                setPolicy(e.target.value);
                startNewSession({ policy: e.target.value, task_id: session?.current_task?.task_id ?? null });
              }}
              className="w-full rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs font-medium text-slate-800"
            >
              <optgroup label="Recorded Benchmark Policies">
                {recordedPolicies.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.name}
                  </option>
                ))}
              </optgroup>
              {otherPolicies.length > 0 && (
                <optgroup label="Other Implemented Policies">
                  {otherPolicies.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.name}
                    </option>
                  ))}
                </optgroup>
              )}
            </select>
          </div>

          {/* D. Execution Mode */}
          <div className="space-y-1">
            <label className="text-[11px] font-semibold text-slate-700 block">
              Execution Mode
            </label>
            <div className="grid grid-cols-1 gap-1">
              {[
                { id: 'roleplay', label: 'Interactive Role-Play' },
                { id: 'auto', label: 'Automated Simulator' },
                { id: 'replay', label: 'Recorded Replay (v2)' },
              ].map((m) => (
                <button
                  key={m.id}
                  onClick={() => {
                    const nextMode = m.id as typeof mode;
                    setMode(nextMode);
                    startNewSession({ mode: nextMode, task_id: nextMode === 'replay' ? 'code_001' : null });
                  }}
                  className={`text-left px-2.5 py-1.5 rounded-lg text-xs border transition-all ${
                    mode === m.id
                      ? 'bg-slate-900 text-white border-slate-900 font-semibold'
                      : 'bg-slate-50 text-slate-700 border-slate-200 hover:bg-slate-100'
                  }`}
                >
                  {m.label}
                </button>
              ))}
            </div>
          </div>

          {/* Scenario Library */}
          <div className="space-y-1">
            <label className="text-[11px] font-semibold text-slate-700 block">
              Scenarios ({scenarios.length})
            </label>
            <select
              aria-label="Scenario Library"
              value={selectedScenarioId}
              onChange={(e) => handleSelectScenario(e.target.value)}
              className="w-full rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs text-slate-800"
            >
              <option value="">Choose a reproducible scenario...</option>
              {scenarios.map((sc) => (
                <option key={sc.id} value={sc.id}>
                  {sc.title} [{sc.provenance === 'colab_replay' ? 'Colab' : 'Demo'}]
                </option>
              ))}
            </select>
            {selectedScenarioId && (
              <p className="text-[10px] text-slate-500 leading-snug pt-0.5">
                {scenarios.find((s) => s.id === selectedScenarioId)?.description}
              </p>
            )}
          </div>

          {/* E. Expandable Advanced Configuration */}
          <div className="border-t border-slate-200 pt-2">
            <button
              onClick={() => setShowAdvanced(!showAdvanced)}
              className="w-full flex items-center justify-between text-xs font-medium text-slate-600 hover:text-slate-900"
            >
              <span className="inline-flex items-center gap-1.5">
                <Settings2 className="w-3.5 h-3.5" />
                <span>Advanced Config</span>
              </span>
              {showAdvanced ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
            </button>

            {showAdvanced && (
              <div className="mt-2.5 space-y-2 text-[11px] font-mono">
                <label className="flex items-center justify-between gap-2">
                  <span className="text-slate-600">Seed</span>
                  <input
                    type="number"
                    value={seed}
                    onChange={(e) => setSeed(Number(e.target.value) || 0)}
                    className="w-20 rounded border border-slate-200 px-2 py-1 text-right bg-slate-50"
                  />
                </label>
                <label className="flex items-center justify-between gap-2">
                  <span className="text-slate-600">Session Len</span>
                  <select
                    value={sessionLength}
                    onChange={(e) => setSessionLength(Number(e.target.value))}
                    className="rounded border border-slate-200 px-2 py-1 bg-slate-50"
                  >
                    <option value={4}>4 tasks</option>
                    <option value={8}>8 tasks</option>
                  </select>
                </label>
                <label className="flex items-center justify-between gap-2">
                  <span className="text-slate-600">Train Eps</span>
                  <select
                    value={trainEpisodes}
                    onChange={(e) => setTrainEpisodes(Number(e.target.value))}
                    className="rounded border border-slate-200 px-2 py-1 bg-slate-50"
                  >
                    <option value={0}>0 (Untrained)</option>
                    <option value={300}>300</option>
                    <option value={1000}>1000</option>
                  </select>
                </label>
                <label className="flex items-center justify-between gap-2">
                  <span className="text-slate-600">Transfer Reps</span>
                  <input
                    type="number"
                    value={transferRepeats}
                    min={1}
                    max={50}
                    onChange={(e) => setTransferRepeats(Number(e.target.value) || 20)}
                    className="w-20 rounded border border-slate-200 px-2 py-1 text-right bg-slate-50"
                  />
                </label>
                <label className="flex items-center justify-between gap-2 pt-1">
                  <span className="text-slate-600">Frozen Eval</span>
                  <input
                    type="checkbox"
                    checked={freezePolicy}
                    onChange={(e) => setFreezePolicy(e.target.checked)}
                  />
                </label>
                <button
                  onClick={() => startNewSession({ task_id: null })}
                  className="w-full py-1.5 rounded-lg bg-slate-100 hover:bg-slate-200 text-slate-800 font-semibold"
                >
                  Apply &amp; Restart
                </button>
              </div>
            )}
          </div>
        </aside>

        {/* CENTER CONVERSATIONAL WORKSPACE */}
        <section className="flex-1 min-w-0 rounded-2xl border border-slate-200 bg-white shadow-xs flex flex-col overflow-hidden">
          {/* Compact Top Status & L0-L4 Progression Strip */}
          <div className="px-5 py-3 border-b border-slate-200/80 bg-slate-50/60 flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2.5 text-xs">
              <span className="font-semibold text-slate-900">
                Interactive Tutor
              </span>
              {session && (
                <span className="text-slate-500 font-mono text-[11px]">
                  Fam {session.family} · {session.profile} · {session.policy} · Task {Math.min(session.task_index + 1, session.total_tasks)}/{session.total_tasks}
                </span>
              )}
              {statusHintNote && (
                <span className="inline-flex items-center gap-1 text-[11px] font-mono text-cyan-700 animate-pulse">
                  <Sparkles className="w-3 h-3" />
                  <span>{statusHintNote}</span>
                </span>
              )}
            </div>

            <div className="flex items-center gap-2">
              {/* Compact L0-L4 Assistance Progression Indicator */}
              {session && (
                <div className="flex items-center gap-1 font-mono text-[10px]" title="Actual assistance progression & op cap">
                  {session.ladder_status.map((st) => (
                    <span
                      key={st.level}
                      className={`inline-flex items-center gap-0.5 px-2 py-0.5 rounded-full border ${
                        st.locked
                          ? 'bg-slate-100 border-slate-200 text-slate-400'
                          : st.active
                          ? 'bg-cyan-600 border-cyan-600 text-white font-bold'
                          : st.completed
                          ? 'bg-emerald-50 border-emerald-300 text-emerald-800'
                          : 'bg-white border-slate-200 text-slate-500'
                      }`}
                    >
                      <span>L{st.level}</span>
                      {st.locked ? (
                        <Lock className="w-2.5 h-2.5" />
                      ) : st.active ? (
                        <span>●</span>
                      ) : st.completed ? (
                        <span>✓</span>
                      ) : (
                        <span>○</span>
                      )}
                    </span>
                  ))}
                </div>
              )}

              <button
                onClick={() => setDrawerOpen(!drawerOpen)}
                className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full border border-slate-200 bg-white text-xs text-slate-700 hover:bg-slate-100"
                title={drawerOpen ? 'Hide Research Insights' : 'Show Research Insights'}
              >
                {drawerOpen ? <PanelRightClose className="w-3.5 h-3.5" /> : <PanelRightOpen className="w-3.5 h-3.5" />}
                <span className="hidden sm:inline">Insights</span>
              </button>
            </div>
          </div>

          {/* Scrollable Conversation Stream */}
          <div className="flex-1 overflow-y-auto px-5 py-5 space-y-4">
            {session?.messages.map((msg) => {
              const isSelected = selectedEventId === msg.event_id;
              const isStudent = msg.role === 'student';
              const isSystem = msg.role === 'system';

              return (
                <div
                  key={msg.id}
                  onClick={() => setSelectedEventId(msg.event_id)}
                  className={`cursor-pointer transition-all ${
                    isStudent ? 'flex justify-end' : 'flex justify-start'
                  }`}
                >
                  <div
                    className={`max-w-[85%] rounded-2xl px-4 py-3 text-sm leading-relaxed border transition-all ${
                      isStudent
                        ? 'bg-cyan-50/85 border-cyan-200 text-slate-900'
                        : isSystem
                        ? 'bg-slate-50 border-slate-200 text-slate-600 text-xs font-mono'
                        : 'bg-white border-slate-200 text-slate-800 shadow-xs'
                    } ${isSelected ? 'ring-2 ring-cyan-400/50' : 'hover:border-slate-300'}`}
                  >
                    <div className="flex items-center justify-between gap-3 mb-1">
                      <span className="inline-flex items-center gap-1.5 text-[11px] font-semibold text-slate-600">
                        {isStudent ? (
                          <User className="w-3.5 h-3.5 text-cyan-700" />
                        ) : isSystem ? (
                          <Sparkles className="w-3.5 h-3.5 text-slate-500" />
                        ) : (
                          <Bot className="w-3.5 h-3.5 text-blue-600" />
                        )}
                        <span>{msg.title}</span>
                      </span>
                      {msg.meta?.route && (
                        <span className="text-[10px] font-mono text-slate-400">
                          {msg.meta.route} · L{msg.meta.actual_level ?? 0}
                        </span>
                      )}
                    </div>
                    <pre className="whitespace-pre-wrap font-sans text-sm leading-relaxed break-words">
                      {msg.text}
                    </pre>
                    {msg.meta?.grading_note && (
                      <div className="mt-1.5 text-[11px] font-mono text-slate-500 border-t border-slate-200/70 pt-1">
                        {msg.meta.grading_note}
                      </div>
                    )}
                  </div>
                </div>
              );
            })}

            {/* Optional Post-Task Recorded Hint Comparison ONLY after TASK_COMPLETED / SESSION_COMPLETED */}
            {session?.post_task_archive && (
              <div className="rounded-xl border border-slate-200 bg-slate-50/70 p-3 space-y-2 text-xs">
                <button
                  onClick={() => setShowPostTaskArchive(!showPostTaskArchive)}
                  className="w-full flex items-center justify-between font-medium text-slate-700"
                >
                  <span>Post-Task Archive: Compare Recorded Hints for Completed Task (L0–L4)</span>
                  {showPostTaskArchive ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
                </button>
                {showPostTaskArchive && (
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 pt-1">
                    {session.post_task_archive.map((h) => (
                      <div key={h.level} className="rounded-lg bg-white border border-slate-200 p-2.5 text-[11px]">
                        <div className="font-mono font-bold text-slate-700 mb-0.5">
                          L{h.level} ({h.source})
                        </div>
                        <pre className="whitespace-pre-wrap font-sans text-slate-600">{h.text}</pre>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}

            {/* Custom Unmatched Question Notice when Live LLM: Off */}
            {customNotice && (
              <div className="rounded-2xl border border-amber-300 bg-amber-50 p-4 space-y-2.5 text-xs text-amber-950">
                <div className="flex items-start gap-2 font-semibold">
                  <AlertTriangle className="w-4 h-4 text-amber-600 shrink-0 mt-0.5" />
                  <span>{customNotice.reason}</span>
                </div>
                <div className="text-slate-700">
                  Live Qwen weights are unavailable locally, so unrelated cached hints are never substituted. Select a related recorded task below:
                </div>
                <div className="flex flex-wrap gap-2">
                  {customNotice.suggestions.map((s) => (
                    <button
                      key={s.task_id}
                      onClick={() => handleAskQuestion(s.prompt_preview, s.task_id)}
                      className="px-3 py-1.5 rounded-lg bg-white border border-amber-300 hover:border-cyan-500 text-left text-[11px] font-mono text-cyan-800"
                    >
                      {s.task_id} ({s.domain}): {s.prompt_preview.slice(0, 58)}...
                    </button>
                  ))}
                </div>
              </div>
            )}

            {error && (
              <div className="rounded-xl border border-rose-300 bg-rose-50 px-4 py-2.5 text-xs text-rose-800">
                {error}
              </div>
            )}

            <div ref={chatEndRef} />
          </div>

          {/* Bottom Interactive Action Bar & Composer */}
          <div className="border-t border-slate-200 bg-slate-50/70 px-4 py-3 space-y-2.5">
            {/* Next Step Bar + Automated Playback */}
            {session && session.state !== 'AWAITING_QUESTION' && (
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-xs font-mono text-slate-600">
                  {session.composer_prompt || `State: ${session.state}`}
                </span>
                <div className="flex items-center gap-2">
                  {session.mode === 'auto' && session.state !== 'SESSION_COMPLETED' && (
                    <button
                      onClick={() => setAutoPlay(!autoPlay)}
                      className="inline-flex items-center gap-1 px-3 py-1.5 rounded-full border border-slate-300 bg-white text-xs font-medium text-slate-700 hover:bg-slate-100"
                    >
                      {autoPlay ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5 fill-current" />}
                      <span>{autoPlay ? 'Pause Auto' : 'Auto-Run'}</span>
                    </button>
                  )}

                  {session.state !== 'SESSION_COMPLETED' && (
                    <button
                      onClick={() => handleNextStep()}
                      disabled={busy || session.next_step_disabled}
                      className="inline-flex items-center gap-1.5 px-4 py-1.5 rounded-full bg-gradient-to-r from-cyan-500 to-blue-600 text-white text-xs font-semibold shadow-sm hover:brightness-105 disabled:opacity-45"
                    >
                      <span>{busy ? 'Processing...' : session.next_step_label}</span>
                      <ChevronRight className="w-3.5 h-3.5" />
                    </button>
                  )}
                </div>
              </div>
            )}

            {/* Case 1: Asking initial or follow-up question */}
            {session?.state === 'AWAITING_QUESTION' && (
              <div className="space-y-2">
                <div className="flex flex-wrap gap-1.5 text-[11px]">
                  <span className="text-slate-500 font-medium self-center">Try asking:</span>
                  <button
                    onClick={() => handleAskQuestion('Can you help me implement counting sort?', 'code_001')}
                    className="px-2.5 py-1 rounded-full bg-white border border-slate-200 hover:border-cyan-400 text-slate-700"
                  >
                    &ldquo;Can you help me implement counting sort?&rdquo;
                  </button>
                  <button
                    onClick={() => handleAskQuestion('Verify SciFact claim sci_001', 'sci_001')}
                    className="px-2.5 py-1 rounded-full bg-white border border-slate-200 hover:border-cyan-400 text-slate-700"
                  >
                    Verify Science Claim (sci_001)
                  </button>
                </div>
                <div className="flex gap-2">
                  <textarea
                    rows={2}
                    value={questionInput}
                    onChange={(e) => setQuestionInput(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter' && !e.shiftKey) {
                        e.preventDefault();
                        handleAskQuestion();
                      }
                    }}
                    placeholder="Ask a Coding or Science question..."
                    className="flex-1 rounded-xl border border-slate-300 bg-white px-3.5 py-2 text-sm text-slate-900 focus:outline-none focus:border-cyan-500"
                  />
                  <button
                    disabled={busy || !questionInput.trim()}
                    onClick={() => handleAskQuestion()}
                    className="px-5 rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 text-white text-xs font-semibold shadow-sm hover:brightness-105 disabled:opacity-45 inline-flex items-center gap-1.5"
                  >
                    <Send className="w-3.5 h-3.5" />
                    <span>Send</span>
                  </button>
                </div>
              </div>
            )}

            {/* Case 2: Mandatory Student Answer Composer (Role-Play Mode) */}
            {session?.waiting_for_student_answer && session.mode === 'roleplay' && (
              <div className="rounded-xl bg-white border-2 border-cyan-400 p-3 space-y-2.5">
                <div className="flex items-center justify-between text-xs font-semibold text-cyan-800">
                  <span className="inline-flex items-center gap-1.5">
                    {session.current_task.domain === 'coding' ? (
                      <Code2 className="w-3.5 h-3.5" />
                    ) : (
                      <FlaskConical className="w-3.5 h-3.5" />
                    )}
                    <span>{session.composer_prompt}</span>
                  </span>
                  <span className="font-mono text-[10px] text-slate-500">
                    {session.current_task.domain === 'coding' ? 'Python AST checked · Self-report outcome' : 'Claim label checked honestly'}
                  </span>
                </div>

                {session.current_task.domain === 'science' && (
                  <div className="flex items-center gap-2 text-xs font-mono">
                    <span className="text-slate-600">Claim Verdict:</span>
                    {['SUPPORT', 'CONTRADICT', 'Uncertain'].map((lbl) => (
                      <button
                        key={lbl}
                        onClick={() => setScienceLabel(lbl)}
                        className={`px-2.5 py-1 rounded-full border ${
                          scienceLabel === lbl
                            ? 'bg-cyan-600 border-cyan-600 text-white font-semibold'
                            : 'bg-slate-50 border-slate-200 text-slate-700'
                        }`}
                      >
                        {lbl}
                      </button>
                    ))}
                  </div>
                )}

                <textarea
                  ref={answerRef}
                  rows={session.current_task.domain === 'coding' ? 3 : 2}
                  value={answerInput}
                  onChange={(e) => setAnswerInput(e.target.value)}
                  placeholder={
                    session.current_task.domain === 'coding'
                      ? 'Write your Python solution or approach here...'
                      : 'Cite supporting evidence or reasoning for your claim label...'
                  }
                  className={`w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs text-slate-900 focus:outline-none focus:border-cyan-500 ${
                    session.current_task.domain === 'coding' ? 'font-mono' : ''
                  }`}
                />

                <div className="flex flex-wrap items-center justify-end gap-2">
                  {session.current_task.domain === 'science' ? (
                    <button
                      disabled={busy}
                      onClick={() =>
                        handleNextStep({
                          student_answer: answerInput || `Claim verdict: ${scienceLabel}`,
                          user_label: scienceLabel,
                        })
                      }
                      className="px-4 py-1.5 rounded-full bg-gradient-to-r from-cyan-500 to-blue-600 text-white text-xs font-semibold shadow-sm hover:brightness-105"
                    >
                      Submit Verdict &amp; Evidence
                    </button>
                  ) : (
                    <>
                      <button
                        disabled={busy}
                        onClick={() =>
                          handleNextStep({
                            student_answer: answerInput || 'Attempted solution — still need guidance.',
                            self_outcome: 'failed',
                          })
                        }
                        className="px-3.5 py-1.5 rounded-full border border-amber-300 bg-amber-50 text-amber-900 text-xs font-semibold hover:bg-amber-100"
                      >
                        Submit &amp; Request Guidance
                      </button>
                      <button
                        disabled={busy}
                        onClick={() =>
                          handleNextStep({
                            student_answer: answerInput || 'Completed solution independently.',
                            self_outcome: 'succeeded',
                          })
                        }
                        className="px-4 py-1.5 rounded-full bg-gradient-to-r from-emerald-500 to-teal-600 text-white text-xs font-semibold shadow-sm hover:brightness-105"
                      >
                        Submit &amp; Mark Solved
                      </button>
                    </>
                  )}
                </div>
              </div>
            )}
          </div>
        </section>

        {/* RIGHT SIDEBAR: Collapsible Research Insights Drawer (320px) */}
        {drawerOpen && (
          <aside className="w-full lg:w-[330px] shrink-0 rounded-2xl border border-slate-200 bg-white/95 shadow-xs p-3.5 flex flex-col gap-3 lg:overflow-y-auto">
            <div className="flex items-center justify-between border-b border-slate-200 pb-2">
              <span className="text-xs font-bold uppercase tracking-wider text-slate-600">
                Research Insights
              </span>
              {activeSnap && (
                <span className="text-[10px] font-mono px-2 py-0.5 rounded-full bg-slate-100 text-slate-700">
                  {activeSnap.event_id}
                </span>
              )}
            </div>

            {/* Compact Observable KPI Summary */}
            {session && (
              <div className="grid grid-cols-2 gap-2 text-xs">
                <div className="rounded-xl bg-slate-50 border border-slate-200 p-2.5">
                  <div className="text-[10px] text-slate-500">Route / Level</div>
                  <div className="font-mono font-bold text-slate-900 mt-0.5">
                    {activeSnap ? `${activeSnap.decision.route === 'HUMAN_FIRST' ? 'HF' : 'AI'} · L${activeSnap.decision.actual_level}` : '—'}
                  </div>
                </div>
                <div className="rounded-xl bg-slate-50 border border-slate-200 p-2.5">
                  <div className="text-[10px] text-slate-500">Transfer Pre &rarr; Post</div>
                  <div className="font-mono font-bold text-emerald-700 mt-0.5">
                    {session.pre_transfer}% &rarr; {session.post_transfer ?? '—'}%
                  </div>
                </div>
                <div className="rounded-xl bg-cyan-50/70 border border-cyan-200 p-2.5">
                  <div className="text-[10px] text-cyan-800">Coding Knowledge</div>
                  <div className="font-mono font-bold text-slate-900 mt-0.5">
                    {activeSnap ? `${activeSnap.knowledge.coding_before.toFixed(2)} → ${activeSnap.knowledge.coding_after.toFixed(2)}` : session.knowledge_summary.coding.toFixed(2)}
                  </div>
                </div>
                <div className="rounded-xl bg-purple-50/70 border border-purple-200 p-2.5">
                  <div className="text-[10px] text-purple-800">Science Knowledge</div>
                  <div className="font-mono font-bold text-slate-900 mt-0.5">
                    {activeSnap ? `${activeSnap.knowledge.science_before.toFixed(2)} → ${activeSnap.knowledge.science_after.toFixed(2)}` : session.knowledge_summary.science.toFixed(2)}
                  </div>
                </div>
              </div>
            )}

            {/* Optional 3-Family Comparison Summary */}
            {session?.family_comparison && (
              <div className="rounded-xl border border-slate-200 bg-slate-50 p-2.5 text-[11px] font-mono space-y-1">
                <div className="font-sans font-bold text-slate-800">3-Family Cross Check (Same Seed &amp; Tasks)</div>
                {(['A', 'B', 'C'] as const).map((f) => {
                  const s = session.family_comparison?.[f];
                  if (!s) return null;
                  return (
                    <div key={f} className="flex justify-between text-slate-700">
                      <span>Family {f}:</span>
                      <span>
                        Imm {s.immediate_success_rate}% · Trans {s.post_transfer}% ({s.transfer_gain_pp >= 0 ? '+' : ''}{s.transfer_gain_pp}pp)
                      </span>
                    </div>
                  );
                })}
              </div>
            )}

            {/* 5 Inspector Tabs */}
            <div className="flex flex-wrap gap-1 border-b border-slate-200 pb-2 text-[11px] font-medium">
              {[
                { id: 'decision', label: 'Decision' },
                { id: 'knowledge', label: 'Knowledge' },
                { id: 'hint_pipeline', label: 'Hint' },
                { id: 'reward', label: 'Reward' },
                { id: 'transfer', label: 'Transfer' },
              ].map((t) => (
                <button
                  key={t.id}
                  onClick={() => setInspectorTab(t.id as InspectorTab)}
                  className={`px-2.5 py-1 rounded-full transition-colors ${
                    inspectorTab === t.id
                      ? 'bg-slate-900 text-white'
                      : 'bg-slate-100 text-slate-600 hover:bg-slate-200'
                  }`}
                >
                  {t.label}
                </button>
              ))}
            </div>

            {activeSnap && (
              <div className="flex-1 text-xs space-y-3 overflow-y-auto pr-0.5">
                {inspectorTab === 'decision' && (
                  <div className="space-y-2.5 font-mono text-[11px]">
                    <div className="rounded-xl bg-slate-50 border border-slate-200 p-2.5 space-y-1">
                      <div>Policy: <strong>{activeSnap.decision.policy}</strong></div>
                      <div>Route: <strong>{activeSnap.decision.route}</strong> (Action #{activeSnap.decision.action_id})</div>
                      <div>Requested: L{activeSnap.decision.requested_level} · Cap: L{activeSnap.decision.op_cap} · Actual: <strong>L{activeSnap.decision.actual_level}</strong></div>
                    </div>
                    <p className="font-sans text-xs text-slate-700 leading-relaxed bg-white border border-slate-200 rounded-xl p-2.5">
                      {activeSnap.decision.policy_inspector.reason}
                    </p>
                    <div className="rounded-xl bg-slate-50 border border-slate-200 p-2.5 space-y-1">
                      <div className="text-[10px] text-slate-500 uppercase">8D Observable State</div>
                      <div className="text-slate-800">[{activeSnap.decision.obs_before.join(', ')}] &rarr; [{activeSnap.decision.obs_after.join(', ')}]</div>
                      <div className="text-[10px] text-slate-500 pt-1">Valid Actions Mask (Why This Response?):</div>
                      <div className="flex flex-wrap gap-1">
                        {Array.from({ length: 10 }, (_, a) => {
                          const ok = activeSnap.decision.valid_actions.includes(a);
                          return (
                            <span
                              key={a}
                              className={`px-1.5 py-0.5 rounded border text-[10px] ${
                                activeSnap.decision.action_id === a
                                  ? 'bg-cyan-600 text-white border-cyan-600 font-bold'
                                  : ok
                                  ? 'bg-white border-slate-200 text-slate-700'
                                  : 'bg-slate-100 border-slate-200 text-slate-400 line-through'
                              }`}
                            >
                              {a < 5 ? `HF${a}` : `AI${a - 5}`}
                            </span>
                          );
                        })}
                      </div>
                    </div>
                  </div>
                )}

                {inspectorTab === 'knowledge' && (
                  <div className="space-y-2.5 text-xs">
                    <div className="rounded-xl bg-slate-50 border border-slate-200 p-2.5 font-mono text-[11px] space-y-1">
                      <div>Evidence weight L{activeSnap.decision.actual_level} = <strong>{activeSnap.knowledge.level_weight_used}</strong></div>
                      <div>Formula: K = (weighted_success + 2) / (evidence + 4)</div>
                    </div>

                    <button
                      onClick={() => setShowFullMatrix(!showFullMatrix)}
                      className="w-full flex items-center justify-between px-3 py-1.5 rounded-lg border border-slate-200 bg-white text-[11px] font-medium text-slate-700"
                    >
                      <span>Expand 4×2 Domain-Operation Matrix</span>
                      {showFullMatrix ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
                    </button>

                    {showFullMatrix && (
                      <div className="rounded-xl border border-slate-200 bg-white p-2 font-mono text-[10px] space-y-1">
                        {activeSnap.knowledge.after.matrix.map((row) => (
                          <div key={row.op} className="grid grid-cols-3 gap-1 py-0.5 border-b border-slate-100 last:border-0">
                            <span className="truncate text-slate-700">{row.op}</span>
                            <span className="text-center text-cyan-800">{row.coding.value.toFixed(2)}</span>
                            <span className="text-center text-purple-800">{row.science.value.toFixed(2)}</span>
                          </div>
                        ))}
                      </div>
                    )}

                    {/* Strictly isolated Researcher-Only Private Diagnostics */}
                    <div className="pt-1 border-t border-slate-200">
                      <button
                        onClick={() => setShowPrivateDiag(!showPrivateDiag)}
                        className="w-full flex items-center justify-between px-3 py-1.5 rounded-lg bg-slate-100 text-[11px] font-mono text-slate-700"
                      >
                        <span className="inline-flex items-center gap-1.5">
                          {showPrivateDiag ? <Eye className="w-3.5 h-3.5" /> : <EyeOff className="w-3.5 h-3.5" />}
                          <span>Researcher-Only Private State</span>
                        </span>
                        <ChevronLeft className={`w-3.5 h-3.5 transition-transform ${showPrivateDiag ? '-rotate-90' : ''}`} />
                      </button>
                      {showPrivateDiag && (
                        <div className="mt-1.5 rounded-lg bg-purple-50 border border-purple-200 p-2.5 text-[11px] font-mono text-purple-950 space-y-1">
                          <div>Mastery: {activeSnap.knowledge.researcher_private.mastery_before_pct}% &rarr; {activeSnap.knowledge.researcher_private.mastery_after_pct}%</div>
                          <div>Dependence: {activeSnap.knowledge.researcher_private.dependence_pct}%</div>
                          <div>Transfer Dmg: {activeSnap.knowledge.researcher_private.transfer_damage_before_pct}% &rarr; {activeSnap.knowledge.researcher_private.transfer_damage_after_pct}%</div>
                          <div className="text-[10px] text-purple-700 font-sans pt-0.5">
                            Strictly excluded from RL policy inputs.
                          </div>
                        </div>
                      )}
                    </div>
                  </div>
                )}

                {inspectorTab === 'hint_pipeline' && (
                  <div className="space-y-2 text-[11px] font-mono">
                    <div className="rounded-xl bg-slate-50 border border-slate-200 p-2.5 space-y-1">
                      <div>Task: <strong>{activeSnap.task_id}</strong> ({activeSnap.operation})</div>
                      <div>Source: <strong>{activeSnap.hint_pipeline?.final_hint?.source ?? activeSnap.hint_pipeline?.hint?.source ?? 'n/a'}</strong></div>
                      <div>Compliant: {String(activeSnap.hint_pipeline?.final_hint?.compliant ?? activeSnap.hint_pipeline?.hint?.compliant ?? true)}</div>
                    </div>
                    {activeSnap.hint_pipeline?.attempts_trace?.[0]?.user_prompt && (
                      <div className="rounded-xl bg-white border border-slate-200 p-2.5">
                        <div className="text-[10px] text-slate-500 uppercase mb-1">Assembled v8 Prompt</div>
                        <pre className="whitespace-pre-wrap text-[10px] text-slate-700 max-h-40 overflow-y-auto">
                          {activeSnap.hint_pipeline.attempts_trace[0].user_prompt}
                        </pre>
                      </div>
                    )}
                  </div>
                )}

                {inspectorTab === 'reward' && (
                  <div className="rounded-xl bg-slate-50 border border-slate-200 p-3 font-mono text-[11px] space-y-1.5">
                    <div className="flex justify-between"><span>Progress (+1.0):</span><strong>+{activeSnap.reward.progress_term}</strong></div>
                    <div className="flex justify-between"><span>Takeover Penalty:</span><strong>{activeSnap.reward.takeover_term}</strong></div>
                    <div className="flex justify-between"><span>Full L4 Penalty:</span><strong>{activeSnap.reward.full_assist_term}</strong></div>
                    <div className="flex justify-between"><span>Terminal Transfer:</span><strong>{activeSnap.reward.transfer_term}</strong></div>
                    <div className="flex justify-between border-t border-slate-200 pt-1.5 text-cyan-800">
                      <span>Step / Cumulative:</span>
                      <strong>{activeSnap.reward.step_reward} / {activeSnap.reward.cumulative_reward}</strong>
                    </div>
                  </div>
                )}

                {inspectorTab === 'transfer' && (
                  <div className="rounded-xl bg-slate-50 border border-slate-200 p-3 font-mono text-[11px] space-y-1.5">
                    <div className="flex justify-between"><span>Pre-Transfer Baseline:</span><strong>{activeSnap.transfer.pre_transfer}%</strong></div>
                    <div className="flex justify-between"><span>Post-Transfer Est:</span><strong>{activeSnap.transfer.post_transfer ?? 'Pending'}%</strong></div>
                    <div className="flex justify-between"><span>Transfer Gain:</span><strong>{activeSnap.transfer.transfer_gain_pp >= 0 ? '+' : ''}{activeSnap.transfer.transfer_gain_pp} pp</strong></div>
                    <div className="text-[10px] font-sans text-slate-600 pt-1 border-t border-slate-200">
                      Seed {session?.seed} · {transferRepeats} unaided repeats per paired variant.
                    </div>
                  </div>
                )}
              </div>
            )}
          </aside>
        )}
      </div>
    </div>
  );
};
