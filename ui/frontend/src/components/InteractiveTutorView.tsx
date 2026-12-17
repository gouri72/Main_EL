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
  TutorAssistanceOption,
  TutorScenario,
  TutorSessionState,
} from '../types';

interface InteractiveTutorViewProps {
  config: AppConfig | null;
}

type InspectorTab = 'decision' | 'knowledge' | 'hint_pipeline' | 'reward' | 'transfer';

export const InteractiveTutorView: React.FC<InteractiveTutorViewProps> = ({ config }) => {
  // Left Sidebar Configuration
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
  const [showVoluntaryAnswer, setShowVoluntaryAnswer] = useState<boolean>(false);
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
    setShowVoluntaryAnswer(false);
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
    setStatusHintNote('Matching task and computing policy recommendation...');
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

  const handleChooseOption = async (level: number) => {
    if (!session || busy) return;
    setBusy(true);
    setError(null);
    setStatusHintNote(`Retrieving Level ${level} guidance...`);
    try {
      const res = await fetch('/api/tutor/choose-level', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ session_id: session.session_id, level }),
      });
      if (!res.ok) throw new Error(await res.text());
      const nextState: TutorSessionState = await res.json();
      setSession(nextState);
      setSelectedEventId(nextState.active_event_id);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not retrieve assistance level');
    } finally {
      setStatusHintNote(null);
      setBusy(false);
    }
  };

  const handleVoluntarySubmit = async (payload: {
    student_answer?: string;
    user_label?: string;
    self_outcome?: string;
  }) => {
    if (!session || busy) return;
    setBusy(true);
    setError(null);
    setStatusHintNote('Recording voluntary attempt and updating KnowledgeEstimator...');
    try {
      const res = await fetch('/api/tutor/submit-attempt', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          session_id: session.session_id,
          student_answer: payload.student_answer ?? '',
          user_label: payload.user_label ?? null,
          self_outcome: payload.self_outcome ?? null,
        }),
      });
      if (!res.ok) throw new Error(await res.text());
      const nextState: TutorSessionState = await res.json();
      setSession(nextState);
      setSelectedEventId(nextState.active_event_id);
      setAnswerInput('');
      setShowVoluntaryAnswer(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Submission failed');
    } finally {
      setStatusHintNote(null);
      setBusy(false);
    }
  };

  const handleAutoNextStep = async () => {
    if (!session || busy || session.next_step_disabled) return;
    setBusy(true);
    setError(null);
    try {
      const res = await fetch('/api/tutor/next', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ session_id: session.session_id }),
      });
      if (!res.ok) throw new Error(await res.text());
      const nextState: TutorSessionState = await res.json();
      setSession(nextState);
      setSelectedEventId(nextState.active_event_id);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Step failed');
      setAutoPlay(false);
    } finally {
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
      handleAutoNextStep();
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

  // Find the latest message index that carries assistance_options so buttons stay below the latest relevant assistant turn
  const latestOptionsMsgIdx = session
    ? session.messages.reduce((acc, m, idx) => (m.meta?.assistance_options ? idx : acc), -1)
    : -1;

  return (
    <div className="pt-20 pb-4 px-3 sm:px-5 max-w-[1440px] mx-auto">
      <div className="flex flex-col lg:flex-row gap-4 lg:h-[calc(100vh-6rem)]">
        {/* LEFT SIDEBAR: Clean Configuration & Scenarios */}
        <aside className="w-full lg:w-[260px] shrink-0 rounded-2xl border border-slate-200 bg-white/95 shadow-xs p-3.5 flex flex-col gap-3.5 lg:overflow-y-auto">
          <div className="flex items-center justify-between gap-2">
            <span className="text-xs font-bold uppercase tracking-wider text-slate-500">
              Configuration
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

          {/* Simulator Family */}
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
                ? 'No direct transfer penalty.'
                : 'Practice growth & forgetting.'}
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

          {/* Learner Profile */}
          <div className="space-y-1">
            <label className="text-[11px] font-semibold text-slate-700 block">
              Learner Profile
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

          {/* Routing Policy */}
          <div className="space-y-1">
            <label className="text-[11px] font-semibold text-slate-700 block">
              Routing Policy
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
                  <option key={p.id} value={p.id}>{p.name}</option>
                ))}
              </optgroup>
              {otherPolicies.length > 0 && (
                <optgroup label="Other Implemented Policies">
                  {otherPolicies.map((p) => (
                    <option key={p.id} value={p.id}>{p.name}</option>
                  ))}
                </optgroup>
              )}
            </select>
          </div>

          {/* Execution Mode */}
          <div className="space-y-1">
            <label className="text-[11px] font-semibold text-slate-700 block">
              Execution Mode
            </label>
            <div className="grid grid-cols-1 gap-1">
              {[
                { id: 'roleplay', label: 'Interactive Exploration' },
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
                      ? 'bg-gradient-to-r from-cyan-500 to-blue-600 text-white border-transparent font-semibold shadow-xs'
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
              <option value="">Select a saved scenario...</option>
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

          {/* Expandable Advanced Config */}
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
          {/* Clean Top Bar (No Confusing L0-L4 Header Buttons) */}
          <div className="px-5 py-3 border-b border-slate-200/80 bg-slate-50/70 flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2.5 text-xs">
              <span className="font-semibold text-slate-900">Interactive Tutor</span>
              <span className="text-slate-300">·</span>
              {session?.current_task ? (
                <span className="text-slate-600 font-mono text-[11px]">
                  {session.current_task.task_id} · {session.current_task.domain} · {session.current_task.operation} (cap L{session.current_task.op_cap})
                </span>
              ) : (
                <span className="text-slate-500 font-mono text-[11px]">
                  Awaiting question · Family {family} · {profile} · {policy}
                </span>
              )}
              {statusHintNote && (
                <span className="inline-flex items-center gap-1 text-[11px] font-mono text-cyan-700 animate-pulse">
                  <Sparkles className="w-3 h-3" />
                  <span>{statusHintNote}</span>
                </span>
              )}
            </div>

            <button
              onClick={() => setDrawerOpen(!drawerOpen)}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full border border-slate-200 bg-white text-xs text-slate-700 hover:bg-slate-100"
            >
              {drawerOpen ? <PanelRightClose className="w-3.5 h-3.5" /> : <PanelRightOpen className="w-3.5 h-3.5" />}
              <span>Insights</span>
            </button>
          </div>

          {/* Conversation Stream */}
          <div className="flex-1 overflow-y-auto px-5 py-6 space-y-5">
            {session?.messages.map((msg, msgIdx) => {
              const isSelected = selectedEventId === msg.event_id;
              const isStudent = msg.role === 'student';
              const isSystem = msg.role === 'system';
              const options: TutorAssistanceOption[] | undefined = msg.meta?.assistance_options;
              const showInteractiveButtons =
                Boolean(options && options.length > 0) &&
                msgIdx === latestOptionsMsgIdx &&
                session.mode === 'roleplay';

              return (
                <div
                  key={msg.id}
                  onClick={() => setSelectedEventId(msg.event_id)}
                  className={`cursor-pointer ${isStudent ? 'flex justify-end' : 'flex flex-col items-start'}`}
                >
                  <div
                    className={`max-w-[88%] rounded-2xl px-4 py-3 text-sm leading-relaxed border transition-all ${
                      isStudent
                        ? 'bg-cyan-50/85 border-cyan-200 text-slate-900'
                        : isSystem
                        ? 'bg-slate-50 border-slate-200 text-slate-600 text-xs font-mono'
                        : 'bg-white border-slate-200 text-slate-800 shadow-xs'
                    } ${isSelected ? 'ring-2 ring-cyan-400/40' : 'hover:border-slate-300'}`}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-3 mb-1">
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

                      <div className="flex items-center gap-2 text-[10px] font-mono text-slate-400">
                        {msg.meta?.provenance_label && (
                          <span className="px-2 py-0.5 rounded-full bg-slate-100 text-slate-600">
                            {msg.meta.provenance_label}
                          </span>
                        )}
                        {msg.meta?.route && msg.meta?.actual_level !== undefined && (
                          <span>
                            Rec: {msg.meta.route} · Delivered L{msg.meta.actual_level}
                          </span>
                        )}
                      </div>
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

                  {/* Five Clearly Labeled Interactive Assistance Options Directly Below Active Assistant Response */}
                  {showInteractiveButtons && options && (
                    <div
                      onClick={(e) => e.stopPropagation()}
                      className="mt-2.5 flex flex-wrap gap-2 max-w-[92%]"
                    >
                      {options.map((opt) => (
                        <button
                          key={opt.level}
                          type="button"
                          disabled={busy || opt.locked}
                          title={opt.lock_reason || `Request ${opt.button_label}`}
                          onClick={() => handleChooseOption(opt.level)}
                          className={`inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl text-xs font-medium border transition-all ${
                            opt.locked
                              ? 'bg-slate-100 border-slate-200 text-slate-400 cursor-not-allowed'
                              : opt.recommended
                              ? 'bg-gradient-to-r from-cyan-500 to-blue-600 text-white border-transparent font-semibold shadow-sm hover:brightness-105'
                              : 'bg-white border-slate-200 text-slate-800 hover:border-cyan-500 hover:bg-cyan-50/50 shadow-xs'
                          }`}
                        >
                          {opt.locked && <Lock className="w-3 h-3 text-slate-400 shrink-0" />}
                          <span>
                            {opt.button_label}
                            {opt.recommended ? ' · Recommended' : ''}
                          </span>
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              );
            })}

            {/* Optional Post-Task Recorded Archive After Completed Task */}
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

            {/* Custom Question Notice when Live LLM: Off */}
            {customNotice && (
              <div className="rounded-2xl border border-amber-300 bg-amber-50 p-4 space-y-2.5 text-xs text-amber-950">
                <div className="flex items-start gap-2 font-semibold">
                  <AlertTriangle className="w-4 h-4 text-amber-600 shrink-0 mt-0.5" />
                  <span>{customNotice.reason}</span>
                </div>
                <div className="text-slate-700">
                  Live Qwen weights are unavailable locally, so unrelated cached hints are never substituted. Select a matching recorded task below:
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

          {/* Persistent Bottom Composer Area */}
          <div className="border-t border-slate-200 bg-slate-50/70 px-4 py-3 space-y-2.5">
            {/* Automated Simulator Controls (Shown ONLY in Auto Sim Mode) */}
            {session?.mode === 'auto' && session.state !== 'AWAITING_QUESTION' && (
              <div className="flex flex-wrap items-center justify-between gap-2 pb-1 border-b border-slate-200/80">
                <span className="text-xs font-mono text-slate-600">
                  Automated Simulator ({session.state}) — Autonomous Policy Control
                </span>
                <div className="flex items-center gap-2">
                  {session.state !== 'SESSION_COMPLETED' && (
                    <>
                      <button
                        onClick={() => setAutoPlay(!autoPlay)}
                        className="inline-flex items-center gap-1 px-3 py-1.5 rounded-full border border-slate-300 bg-white text-xs font-medium text-slate-700 hover:bg-slate-100"
                      >
                        {autoPlay ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5 fill-current" />}
                        <span>{autoPlay ? 'Pause Auto' : 'Auto-Run'}</span>
                      </button>
                      <button
                        onClick={() => handleAutoNextStep()}
                        disabled={busy || session.next_step_disabled}
                        className="inline-flex items-center gap-1.5 px-4 py-1.5 rounded-full bg-gradient-to-r from-cyan-500 to-blue-600 text-white text-xs font-semibold shadow-sm hover:brightness-105 disabled:opacity-45"
                      >
                        <span>{busy ? 'Processing...' : session.next_step_label}</span>
                        <ChevronRight className="w-3.5 h-3.5" />
                      </button>
                    </>
                  )}
                </div>
              </div>
            )}

            {/* Voluntary Answer Submission Drawer (Never Compulsory in Exploration Mode!) */}
            {showVoluntaryAnswer && session?.current_task && session.mode === 'roleplay' && (
              <div className="rounded-xl bg-white border border-cyan-300 p-3 space-y-2.5">
                <div className="flex items-center justify-between text-xs font-semibold text-cyan-800">
                  <span className="inline-flex items-center gap-1.5">
                    {session.current_task.domain === 'coding' ? (
                      <Code2 className="w-3.5 h-3.5" />
                    ) : (
                      <FlaskConical className="w-3.5 h-3.5" />
                    )}
                    <span>Voluntary Attempt · {session.current_task.task_id}</span>
                  </span>
                  <button
                    onClick={() => setShowVoluntaryAnswer(false)}
                    className="text-[11px] font-mono text-slate-500 hover:text-slate-800"
                  >
                    Close
                  </button>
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
                  rows={session.current_task.domain === 'coding' ? 3 : 2}
                  value={answerInput}
                  onChange={(e) => setAnswerInput(e.target.value)}
                  placeholder={
                    session.current_task.domain === 'coding'
                      ? 'Optional: paste your Python attempt here...'
                      : 'Optional: explain your verdict evidence...'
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
                        handleVoluntarySubmit({
                          student_answer: answerInput || `Claim verdict: ${scienceLabel}`,
                          user_label: scienceLabel,
                        })
                      }
                      className="px-4 py-1.5 rounded-full bg-gradient-to-r from-cyan-500 to-blue-600 text-white text-xs font-semibold shadow-xs"
                    >
                      Check Claim Verdict
                    </button>
                  ) : (
                    <>
                      <button
                        disabled={busy}
                        onClick={() =>
                          handleVoluntarySubmit({
                            student_answer: answerInput || 'Attempted solution — still need help.',
                            self_outcome: 'failed',
                          })
                        }
                        className="px-3 py-1.5 rounded-full border border-amber-300 bg-amber-50 text-amber-900 text-xs font-semibold"
                      >
                        Record Unsuccessful Attempt
                      </button>
                      <button
                        disabled={busy}
                        onClick={() =>
                          handleVoluntarySubmit({
                            student_answer: answerInput || 'Completed independently.',
                            self_outcome: 'succeeded',
                          })
                        }
                        className="px-4 py-1.5 rounded-full bg-gradient-to-r from-emerald-500 to-teal-600 text-white text-xs font-semibold shadow-xs"
                      >
                        Record Solved Attempt
                      </button>
                    </>
                  )}
                </div>
              </div>
            )}

            {/* Always-Available Question & Follow-Up Composer */}
            <div className="space-y-2">
              <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
                <div className="flex flex-wrap items-center gap-1.5">
                  <span className="text-slate-500 font-medium">Examples:</span>
                  <button
                    onClick={() => handleAskQuestion('Explain counting sort with an example.', 'code_001')}
                    className="px-2.5 py-0.5 rounded-full bg-white border border-slate-200 hover:border-cyan-400 text-slate-700"
                  >
                    Explain counting sort
                  </button>
                  <button
                    onClick={() => handleAskQuestion('Can you help me implement counting sort?', 'code_001')}
                    className="px-2.5 py-0.5 rounded-full bg-white border border-slate-200 hover:border-cyan-400 text-slate-700"
                  >
                    Implement counting sort
                  </button>
                  <button
                    onClick={() => handleAskQuestion('Verify SciFact claim sci_001', 'sci_001')}
                    className="px-2.5 py-0.5 rounded-full bg-white border border-slate-200 hover:border-cyan-400 text-slate-700"
                  >
                    Verify Science (sci_001)
                  </button>
                </div>

                {session?.mode === 'roleplay' && session.current_task && (
                  <button
                    type="button"
                    onClick={() => setShowVoluntaryAnswer(!showVoluntaryAnswer)}
                    className="px-2.5 py-0.5 rounded-full bg-white border border-slate-300 hover:border-cyan-500 text-slate-700 font-medium"
                  >
                    {showVoluntaryAnswer ? 'Hide Optional Attempt Box' : 'Optional: Submit Your Attempt'}
                  </button>
                )}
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
                  placeholder={
                    session?.current_task
                      ? 'Ask a follow-up (e.g. "Can you provide more guidance?") or a brand new question...'
                      : 'Ask a coding or science question (e.g. "Explain counting sort with an example.")...'
                  }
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
          </div>
        </section>

        {/* RIGHT SIDEBAR: Research Insights Panel */}
        {drawerOpen && (
          <aside className="w-full lg:w-[330px] shrink-0 rounded-2xl border border-slate-200 bg-white/95 shadow-xs p-3.5 flex flex-col gap-3 lg:overflow-y-auto">
            <div className="flex items-center justify-between border-b border-slate-200 pb-2">
              <span className="text-xs font-bold uppercase tracking-wider text-slate-600">
                Research Insights
              </span>
              <span className="text-[10px] font-mono px-2 py-0.5 rounded-full bg-slate-100 text-slate-700">
                {activeSnap?.neutral ? 'Awaiting question' : activeSnap?.event_id ?? 'Awaiting question'}
              </span>
            </div>

            {activeSnap?.neutral || !activeSnap?.decision ? (
              <div className="rounded-xl bg-slate-50 border border-slate-200 p-4 text-xs text-slate-600 space-y-2">
                <div className="font-semibold text-slate-800">Awaiting question</div>
                <p className="leading-relaxed">
                  Routing decisions, recommended assistance, validation checks, and observable knowledge updates appear here once a question is processed.
                </p>
                {session && (
                  <div className="pt-2 border-t border-slate-200 font-mono text-[11px] space-y-1 text-slate-700">
                    <div>Coding Knowledge: {session.knowledge_summary.coding.toFixed(2)}</div>
                    <div>Science Knowledge: {session.knowledge_summary.science.toFixed(2)}</div>
                  </div>
                )}
              </div>
            ) : (
              <>
                {/* Observable Knowledge & Routing Summary */}
                <div className="grid grid-cols-2 gap-2 text-xs">
                  <div className="rounded-xl bg-slate-50 border border-slate-200 p-2.5">
                    <div className="text-[10px] text-slate-500">Recommended</div>
                    <div className="font-mono font-bold text-cyan-800 mt-0.5">
                      {activeSnap.decision.policy_recommended_route ?? activeSnap.decision.route} · L{activeSnap.decision.policy_recommended_level ?? activeSnap.decision.capped_level}
                    </div>
                  </div>
                  <div className="rounded-xl bg-slate-50 border border-slate-200 p-2.5">
                    <div className="text-[10px] text-slate-500">User vs Actual Level</div>
                    <div className="font-mono font-bold text-slate-900 mt-0.5">
                      {activeSnap.decision.user_requested_level !== null && activeSnap.decision.user_requested_level !== undefined
                        ? `User L${activeSnap.decision.user_requested_level} · Del L${activeSnap.decision.actual_level ?? 0}`
                        : activeSnap.decision.actual_level !== null
                        ? `Auto · L${activeSnap.decision.actual_level}`
                        : 'Pending'}
                    </div>
                  </div>
                  <div className="rounded-xl bg-cyan-50/70 border border-cyan-200 p-2.5">
                    <div className="text-[10px] text-cyan-800">Coding Knowledge</div>
                    <div className="font-mono font-bold text-slate-900 mt-0.5">
                      {activeSnap.knowledge.coding_before.toFixed(2)} &rarr; {activeSnap.knowledge.coding_after.toFixed(2)}
                    </div>
                  </div>
                  <div className="rounded-xl bg-purple-50/70 border border-purple-200 p-2.5">
                    <div className="text-[10px] text-purple-800">Science Knowledge</div>
                    <div className="font-mono font-bold text-slate-900 mt-0.5">
                      {activeSnap.knowledge.science_before.toFixed(2)} &rarr; {activeSnap.knowledge.science_after.toFixed(2)}
                    </div>
                  </div>
                </div>

                {session?.family_comparison && (
                  <div className="rounded-xl border border-slate-200 bg-slate-50 p-2.5 text-[11px] font-mono space-y-1">
                    <div className="font-sans font-bold text-slate-800">3-Family Cross Check</div>
                    {(['A', 'B', 'C'] as const).map((f) => {
                      const s = session.family_comparison?.[f];
                      if (!s) return null;
                      return (
                        <div key={f} className="flex justify-between text-slate-700">
                          <span>Fam {f}:</span>
                          <span>Imm {s.immediate_success_rate}% · Trans {s.post_transfer}%</span>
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
                          ? 'bg-gradient-to-r from-cyan-500 to-blue-600 text-white'
                          : 'bg-slate-100 text-slate-600 hover:bg-slate-200'
                      }`}
                    >
                      {t.label}
                    </button>
                  ))}
                </div>

                <div className="flex-1 text-xs space-y-3 overflow-y-auto pr-0.5">
                  {inspectorTab === 'decision' && (
                    <div className="space-y-2.5 font-mono text-[11px]">
                      <div className="rounded-xl bg-slate-50 border border-slate-200 p-2.5 space-y-1">
                        <div>Policy: <strong>{activeSnap.decision.policy}</strong></div>
                        <div>Operation: <strong>{activeSnap.operation}</strong> (Cap L{activeSnap.decision.op_cap})</div>
                        <div>Policy Rec: <strong>{activeSnap.decision.policy_recommended_route} L{activeSnap.decision.policy_recommended_level}</strong></div>
                        <div>
                          User Override:{' '}
                          <strong>
                            {activeSnap.decision.user_requested_level !== null && activeSnap.decision.user_requested_level !== undefined
                              ? `Yes (L${activeSnap.decision.user_requested_level})`
                              : 'None (Policy)'}
                          </strong>
                        </div>
                      </div>
                      <p className="font-sans text-xs text-slate-700 leading-relaxed bg-white border border-slate-200 rounded-xl p-2.5">
                        {activeSnap.decision.policy_inspector.reason}
                      </p>
                      <div className="rounded-xl bg-slate-50 border border-slate-200 p-2.5 space-y-1">
                        <div className="text-[10px] text-slate-500 uppercase">Valid Action Mask (0–9)</div>
                        <div className="flex flex-wrap gap-1">
                          {Array.from({ length: 10 }, (_, a) => {
                            const ok = activeSnap.decision!.valid_actions.includes(a);
                            return (
                              <span
                                key={a}
                                className={`px-1.5 py-0.5 rounded border text-[10px] ${
                                  activeSnap.decision!.action_id === a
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
                        <div>Coding K: {activeSnap.knowledge.coding_before.toFixed(3)} &rarr; {activeSnap.knowledge.coding_after.toFixed(3)}</div>
                        <div>Science K: {activeSnap.knowledge.science_before.toFixed(3)} &rarr; {activeSnap.knowledge.science_after.toFixed(3)}</div>
                        <div className="text-[10px] text-slate-500 pt-0.5 font-sans">
                          Updated only when an actual attempt occurs (never on passive hint clicks).
                        </div>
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
                        <div>Validation: {String(activeSnap.hint_pipeline?.final_hint?.compliant ?? true)} (Leak={String(activeSnap.hint_pipeline?.final_hint?.leakage_flag ?? false)})</div>
                      </div>
                      {activeSnap.hint_pipeline?.attempts_trace?.[0]?.user_prompt && (
                        <div className="rounded-xl bg-white border border-slate-200 p-2.5">
                          <div className="text-[10px] text-slate-500 uppercase mb-1">v8 Prompt</div>
                          <pre className="whitespace-pre-wrap text-[10px] text-slate-700 max-h-40 overflow-y-auto">
                            {activeSnap.hint_pipeline.attempts_trace[0].user_prompt}
                          </pre>
                        </div>
                      )}
                    </div>
                  )}

                  {inspectorTab === 'reward' && activeSnap.reward && (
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
                    </div>
                  )}
                </div>
              </>
            )}
          </aside>
        )}
      </div>
    </div>
  );
};
