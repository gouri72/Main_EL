import React, { useEffect, useRef, useState } from 'react';
import {
  AlertCircle,
  Bot,
  CheckCircle2,
  ChevronRight,
  Lock,
  PanelLeftClose,
  PanelLeftOpen,
  PanelRightClose,
  PanelRightOpen,
  Plus,
  Send,
  Sparkles,
  User,
  XCircle,
} from 'lucide-react';
import { AppConfig, SuggestedTaskItem, TutorSessionState } from '../types';

interface InteractiveTutorViewProps {
  config: AppConfig | null;
}

export const InteractiveTutorView: React.FC<InteractiveTutorViewProps> = ({ config }) => {
  // Left Sidebar Configuration (Strictly Family, Behavior, Policy, New Session)
  const [family, setFamily] = useState<'A' | 'B' | 'C'>('A');
  const [profile, setProfile] = useState<string>('novice');
  const [policy, setPolicy] = useState<string>('rule_adaptive');
  const [leftOpen, setLeftOpen] = useState<boolean>(true);
  const [rightOpen, setRightOpen] = useState<boolean>(true);

  // Conversation & Input State
  const [session, setSession] = useState<TutorSessionState | null>(null);
  const [questionInput, setQuestionInput] = useState<string>('');
  const [answerInput, setAnswerInput] = useState<string>('');
  const [showOptionalAnswer, setShowOptionalAnswer] = useState<boolean>(false);
  const [customSuggestions, setCustomSuggestions] = useState<{
    reason: string;
    items: SuggestedTaskItem[];
  } | null>(null);
  const [busy, setBusy] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const chatEndRef = useRef<HTMLDivElement>(null);
  const stepLockRef = useRef<boolean>(false);

  const startNewSession = async (
    overrides?: Partial<{
      family: 'A' | 'B' | 'C';
      profile: string;
      policy: string;
    }>
  ) => {
    if (stepLockRef.current) return;
    stepLockRef.current = true;
    setBusy(true);
    setError(null);
    setCustomSuggestions(null);
    setShowOptionalAnswer(false);
    setAnswerInput('');
    try {
      const res = await fetch('/api/tutor/start', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          family: overrides?.family ?? family,
          profile: overrides?.profile ?? profile,
          policy: overrides?.policy ?? policy,
          seed: 42,
        }),
      });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(typeof body.detail === "string" ? body.detail : `Request failed (${res.status})`);
      }
      const data: TutorSessionState = await res.json();
      setSession(data);
      setQuestionInput('');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to start tutor session.');
    } finally {
      setBusy(false);
      stepLockRef.current = false;
    }
  };

  useEffect(() => {
    startNewSession();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [session?.messages.length, customSuggestions]);

  const handleAskQuestion = async (overrideText?: string, explicitTaskId?: string) => {
    if (!session || stepLockRef.current) return;
    const text = (overrideText ?? questionInput).trim();
    if (!text) return;

    stepLockRef.current = true;
    setBusy(true);
    setError(null);
    setCustomSuggestions(null);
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
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(typeof body.detail === "string" ? body.detail : `Request failed (${res.status})`);
      }
      const data = await res.json();
      if (!data.question_accepted && data.question_mode === 'MODE_B_CUSTOM_QUESTION') {
        setCustomSuggestions({
          reason: data.reason,
          items: data.suggested_tasks ?? [],
        });
      } else if (data.tutor_state) {
        setSession(data.tutor_state);
        setQuestionInput('');
        setShowOptionalAnswer(false);
        setAnswerInput('');
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to process question.');
    } finally {
      setBusy(false);
      stepLockRef.current = false;
    }
  };

  const handleNextSimulatorStep = async (optionalAnswer?: string) => {
    if (!session || !session.can_step || stepLockRef.current) return;
    stepLockRef.current = true;
    setBusy(true);
    setError(null);
    try {
      const res = await fetch('/api/tutor/next', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          session_id: session.session_id,
          expected_event_id: session.active_event_id,
          student_answer: optionalAnswer?.trim() ? optionalAnswer.trim() : null,
        }),
      });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(typeof body.detail === "string" ? body.detail : `Request failed (${res.status})`);
      }
      const data: TutorSessionState = await res.json();
      setSession(data);
      if (optionalAnswer) {
        setAnswerInput('');
        setShowOptionalAnswer(false);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to advance simulator step.');
    } finally {
      setBusy(false);
      stepLockRef.current = false;
    }
  };

  const families = config?.families ?? [
    { id: 'A', name: 'Family A', description: 'Assistance-sensitive learner with transfer damage.' },
    { id: 'B', name: 'Family B', description: 'Learner without a direct assistance-induced transfer penalty.' },
    { id: 'C', name: 'Family C', description: 'Learner modeled through practice-based knowledge improvement and forgetting.' },
  ];

  const behaviors = config?.behaviors ?? [
    { id: 'novice', label: 'Beginner learner' },
    { id: 'intermediate', label: 'Intermediate learner' },
    { id: 'advanced', label: 'Advanced learner' },
    { id: 'hint-dependent', label: 'Hint-dependent learner' },
    { id: 'help-avoidant', label: 'Help-avoidant learner' },
    { id: 'frustration-prone', label: 'Easily frustrated learner' },
    { id: 'answer-copying', label: 'Answer-copying learner' },
    { id: 'strong-independent', label: 'Strong independent learner' },
  ];

  const policies = config?.policies ?? [];
  const activeFamDesc = families.find((f) => f.id === family)?.description ?? '';
  const panel = session?.assistance_reward;
  const modelStatus = config?.model_status ?? session?.model_status;

  return (
    <div className="pt-20 pb-4 px-3 sm:px-5 max-w-[1480px] mx-auto">
      <div className="flex flex-col lg:flex-row gap-4 lg:h-[calc(100vh-6rem)]">
        {/* LEFT SIDEBAR: Strictly Configuration Only */}
        {leftOpen ? (
          <aside className="w-full lg:w-[250px] shrink-0 rounded-2xl border border-[#E2E8F0] bg-white shadow-sm p-4 flex flex-col justify-between gap-4 lg:overflow-y-auto">
            <div className="space-y-4">
              <div className="flex items-center justify-between">
                <span className="text-xs font-bold uppercase tracking-wider text-[#64748B]">
                  Configuration
                </span>
                <button
                  onClick={() => setLeftOpen(false)}
                  title="Collapse Configuration"
                  className="p-1 rounded-lg text-[#64748B] hover:text-[#0F172A] hover:bg-[#F1F5F9]"
                >
                  <PanelLeftClose className="w-4 h-4" />
                </button>
              </div>

              {/* 1. Simulator Family */}
              <div className="space-y-1.5">
                <label className="text-xs font-semibold text-[#0F172A] block">
                  Simulator Family
                </label>
                <div className="grid grid-cols-3 gap-1.5">
                  {(['A', 'B', 'C'] as const).map((fam) => (
                    <button
                      key={fam}
                      onClick={() => {
                        setFamily(fam);
                        startNewSession({ family: fam });
                      }}
                      disabled={busy}
                      className={`py-1.5 rounded-lg text-xs font-semibold border transition-all ${
                        family === fam
                          ? 'bg-gradient-to-r from-cyan-500 to-blue-600 text-white border-transparent shadow-sm'
                          : 'bg-[#F8FAFC] border-[#E2E8F0] text-[#475569] hover:bg-[#F1F5F9]'
                      }`}
                    >
                      Family {fam}
                    </button>
                  ))}
                </div>
                <p className="text-[11px] text-[#64748B] leading-snug">{activeFamDesc}</p>
              </div>

              {/* 2. Simulator Behavior */}
              <div className="space-y-1.5">
                <label htmlFor="sim-behavior-select" className="text-xs font-semibold text-[#0F172A] block">
                  Simulator Behavior
                </label>
                <select
                  id="sim-behavior-select"
                  value={profile}
                  onChange={(e) => {
                    const nextP = e.target.value;
                    setProfile(nextP);
                    startNewSession({ profile: nextP });
                  }}
                  disabled={busy}
                  className="w-full rounded-lg border border-[#E2E8F0] bg-[#F8FAFC] px-2.5 py-2 text-xs font-medium text-[#0F172A] focus:outline-none focus:ring-2 focus:ring-cyan-500/30"
                >
                  {behaviors.map((b) => (
                    <option key={b.id} value={b.id}>
                      {b.label}
                    </option>
                  ))}
                </select>
              </div>

              {/* 3. Routing Policy */}
              <div className="space-y-1.5">
                <label htmlFor="routing-policy-select" className="text-xs font-semibold text-[#0F172A] block">
                  Routing Policy
                </label>
                <select
                  id="routing-policy-select"
                  value={policy}
                  onChange={(e) => {
                    const nextPol = e.target.value;
                    setPolicy(nextPol);
                    startNewSession({ policy: nextPol });
                  }}
                  disabled={busy}
                  className="w-full rounded-lg border border-[#E2E8F0] bg-[#F8FAFC] px-2.5 py-2 text-xs font-medium text-[#0F172A] focus:outline-none focus:ring-2 focus:ring-cyan-500/30"
                >
                  {policies.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.name}
                    </option>
                  ))}
                </select>
              </div>

              {/* 4. New Session */}
              <button
                onClick={() => startNewSession()}
                disabled={busy}
                className="w-full inline-flex items-center justify-center gap-1.5 px-4 py-2 rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 text-white text-xs font-semibold shadow-sm hover:brightness-105 disabled:opacity-50 transition-all"
              >
                <Plus className="w-3.5 h-3.5" />
                <span>New Session</span>
              </button>
            </div>

            {/* Small quiet model-backend indicator */}
            <div className="pt-3 border-t border-[#E2E8F0] text-[11px] text-[#64748B] flex items-center justify-between">
              <span>Model Backend</span>
              <span className="font-medium text-[#0F172A]">
                {modelStatus?.label ?? 'Checking trained model…'}
              </span>
            </div>
            {modelStatus && !modelStatus.adapter_present && (
              <p className="text-[11px] text-rose-700 leading-snug">
                Original v2 adapter missing. Copy the trained checkpoint to the configured folder (see README).
                No substitute model or cached hints will be used.
              </p>
            )}
            {modelStatus?.load_error && (
              <p className="text-[11px] text-rose-700 leading-snug break-words">{modelStatus.load_error}</p>
            )}
          </aside>
        ) : (
          <div className="shrink-0">
            <button
              onClick={() => setLeftOpen(true)}
              title="Open Configuration"
              className="p-2.5 rounded-xl border border-[#E2E8F0] bg-white text-[#64748B] hover:text-[#0F172A] shadow-xs"
            >
              <PanelLeftOpen className="w-4 h-4" />
            </button>
          </div>
        )}

        {/* CENTER WORKSPACE: Natural AI Tutor Conversation (~60-65% width) */}
        <section className="flex-1 min-w-0 rounded-2xl border border-[#E2E8F0] bg-white shadow-sm flex flex-col overflow-hidden">
          {/* Clean Top Conversation Header */}
          <div className="px-5 py-3 border-b border-[#E2E8F0] flex items-center justify-between gap-2 bg-[#F8FAFC]/80">
            <div className="flex items-center gap-2.5">
              <div className="w-7 h-7 rounded-lg bg-gradient-to-br from-cyan-500 to-blue-600 flex items-center justify-center text-white">
                <Bot className="w-4 h-4" />
              </div>
              <div>
                <h1 className="text-sm font-semibold text-[#0F172A]">Interactive AI Tutor</h1>
                <p className="text-[11px] text-[#64748B]">
                  {session?.current_task
                    ? `${session.current_task.domain === 'coding' ? 'Coding' : 'Science'} · ${session.current_task.operation.replace('_', ' ')}`
                    : 'Ready for a question'}
                </p>
              </div>
            </div>

            <div className="flex items-center gap-2">
              {session?.behavior_label && (
                <span className="hidden sm:inline-flex items-center px-2.5 py-1 rounded-full text-[11px] font-medium bg-white border border-[#E2E8F0] text-[#475569]">
                  Family {session.family} · {session.behavior_label}
                </span>
              )}
              {!rightOpen && (
                <button
                  onClick={() => setRightOpen(true)}
                  title="Show Assistance & Reward"
                  className="p-1.5 rounded-lg border border-[#E2E8F0] bg-white text-[#64748B] hover:text-[#0F172A]"
                >
                  <PanelRightOpen className="w-4 h-4" />
                </button>
              )}
            </div>
          </div>

          {/* Conversation Scroll Stream */}
          <div className="flex-1 overflow-y-auto px-5 py-5 space-y-5 bg-white">
            {session?.messages.map((msg) => {
              const isEvaluator = msg.role === 'student' && !msg.meta?.simulated;
              const isSimulator = msg.role === 'student' && Boolean(msg.meta?.simulated);
              const isTutor = msg.role === 'assistant';

              if (isEvaluator) {
                return (
                  <div key={msg.id} className="flex justify-end">
                    <div className="max-w-[80%] rounded-2xl rounded-tr-sm px-4 py-3 bg-gradient-to-r from-cyan-500 to-blue-600 text-white shadow-xs">
                      <div className="flex items-center gap-1.5 text-[11px] opacity-90 font-medium mb-1">
                        <User className="w-3.5 h-3.5" />
                        <span>{msg.title}</span>
                      </div>
                      <p className="text-sm leading-relaxed whitespace-pre-wrap break-words">{msg.text}</p>
                      {msg.meta?.grade && (
                        <div className="mt-2 border-t border-white/30 pt-2 text-[11px]">
                          <strong>{msg.meta.grade.success ? 'Correct' : 'Incorrect / incomplete'}</strong> · {msg.meta.grade.grading_type.replace(/_/g, ' ')}
                          <p>{msg.meta.grade.note}</p>
                          <p>Grading: {(msg.meta.grade.grading_latency_ms / 1000).toFixed(2)}s</p>
                        </div>
                      )}
                    </div>
                  </div>
                );
              }

              if (isSimulator) {
                const ok = Boolean(msg.meta?.success);
                const flags: string[] = Array.isArray(msg.meta?.flags) ? msg.meta.flags : [];
                return (
                  <div key={msg.id} className="flex justify-end">
                    <div className="max-w-[82%] rounded-2xl rounded-tr-sm px-4 py-3 bg-[#F1F5F9] border border-[#E2E8F0] text-[#0F172A]">
                      <div className="flex flex-wrap items-center justify-between gap-2 mb-1.5">
                        <span className="text-[11px] font-semibold text-[#475569]">
                          {msg.title}
                        </span>
                        <div className="flex items-center gap-1.5">
                          <span
                            className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-semibold ${
                              ok
                                ? 'bg-emerald-50 text-[#059669] border border-emerald-200'
                                : 'bg-rose-50 text-[#DC2626] border border-rose-200'
                            }`}
                          >
                            {ok ? <CheckCircle2 className="w-3 h-3" /> : <XCircle className="w-3 h-3" />}
                            {ok ? 'Correct' : 'Incorrect / incomplete'}
                          </span>
                          {flags.map((flag) => (
                            <span
                              key={flag}
                              className="px-2 py-0.5 rounded-full text-[10px] font-medium bg-amber-50 text-[#D97706] border border-amber-200"
                            >
                              {flag}
                            </span>
                          ))}
                        </div>
                      </div>
                      <p className="text-sm text-[#0F172A] leading-relaxed whitespace-pre-wrap">
                        {msg.text}
                      </p>
                      <div className="mt-1.5 text-[10px] text-[#64748B]">
                        Synthetic student attempt · trained Qwen, not human participant data
                      </div>
                      {msg.meta?.grade && (
                        <div className="mt-2 border-t border-[#E2E8F0] pt-2 text-[11px] text-[#475569]">
                          <strong>Automatic grade · {msg.meta.grade.grading_type.replace(/_/g, ' ')}</strong>
                          <p>{msg.meta.grade.note}</p>
                          <p>Answer: {((msg.meta.answer_generation_ms ?? 0) / 1000).toFixed(2)}s · Grading: {(msg.meta.grade.grading_latency_ms / 1000).toFixed(2)}s</p>
                        </div>
                      )}
                    </div>
                  </div>
                );
              }

              if (isTutor) {
                return (
                  <div key={msg.id} className="flex items-start gap-3">
                    <div className="w-8 h-8 rounded-xl bg-cyan-50 border border-cyan-200 flex items-center justify-center shrink-0 mt-0.5 text-[#0891B2]">
                      <Sparkles className="w-4 h-4" />
                    </div>
                    <div className="flex-1 max-w-[85%] rounded-2xl rounded-tl-sm px-4 py-3.5 bg-[#F8FAFC] border border-[#E2E8F0]">
                      <div className="flex items-center justify-between gap-2 mb-1">
                        <span className="text-xs font-semibold text-[#0F172A]">{msg.title}</span>
                        {msg.meta?.provenance && !msg.meta?.neutral && (
                          <span className="text-[10px] text-[#64748B] font-medium">
                            {msg.meta.provenance}
                          </span>
                        )}
                      </div>
                      <div className="text-sm text-[#0F172A] leading-relaxed whitespace-pre-wrap">
                        {msg.text}
                      </div>
                      {typeof msg.meta?.generation_latency_ms === 'number' && (
                        <div className="mt-1.5 text-[10px] text-[#64748B]">Hint generation: {(msg.meta.generation_latency_ms / 1000).toFixed(2)}s</div>
                      )}
                    </div>
                  </div>
                );
              }

              return null;
            })}

            {/* Unmatched custom question clarification without silent hint substitution */}
            {customSuggestions && (
              <div className="flex items-start gap-3">
                <div className="w-8 h-8 rounded-xl bg-amber-50 border border-amber-200 flex items-center justify-center shrink-0 mt-0.5 text-[#D97706]">
                  <AlertCircle className="w-4 h-4" />
                </div>
                <div className="flex-1 max-w-[88%] rounded-2xl px-4 py-3.5 bg-amber-50/60 border border-amber-200 space-y-2.5">
                  <p className="text-xs text-[#0F172A] leading-relaxed">{customSuggestions.reason}</p>
                  {customSuggestions.items.length > 0 && (
                    <div className="space-y-1.5">
                      <p className="text-[11px] font-semibold text-[#475569]">
                        Choose a related dataset topic to continue:
                      </p>
                      <div className="flex flex-col gap-1.5">
                        {customSuggestions.items.map((item) => (
                          <button
                            key={item.task_id}
                            onClick={() => handleAskQuestion(item.prompt_preview, item.task_id)}
                            disabled={busy}
                            className="text-left px-3 py-2 rounded-xl bg-white border border-[#E2E8F0] hover:border-cyan-400 hover:bg-cyan-50/40 transition-colors text-xs text-[#0F172A]"
                          >
                            <span className="font-semibold text-[#0891B2] uppercase mr-2">
                              {item.domain}
                            </span>
                            <span>{item.prompt_preview}</span>
                          </button>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              </div>
            )}

            {error && (
              <div className="rounded-xl border border-rose-200 bg-rose-50 px-3.5 py-2.5 text-xs text-[#DC2626]">
                {error}
              </div>
            )}

            <div ref={chatEndRef} />
          </div>

          {/* Bottom Composer & Next Simulator Step Bar */}
          <div className="px-4 py-3.5 border-t border-[#E2E8F0] bg-[#F8FAFC] space-y-2.5">
            {session?.can_step && (
              <div className="space-y-2">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <button
                    onClick={() => handleNextSimulatorStep()}
                    disabled={busy}
                    className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 text-white text-xs sm:text-sm font-semibold shadow-sm hover:brightness-105 disabled:opacity-50 transition-all"
                  >
                    <span>{busy ? 'Generating / grading / routing…' : 'Next — Simulator Responds'}</span>
                    <ChevronRight className="w-4 h-4" />
                  </button>

                  {['AWAITING_SIMULATOR_STEP', 'UNAIDED_TRANSFER'].includes(session.state) && (
                    <button
                      onClick={() => setShowOptionalAnswer((v) => !v)}
                      className="text-xs font-medium text-[#64748B] hover:text-[#0891B2] transition-colors"
                    >
                      {showOptionalAnswer ? 'Hide custom answer box' : 'Or type an answer instead'}
                    </button>
                  )}
                </div>

                {showOptionalAnswer && ['AWAITING_SIMULATOR_STEP', 'UNAIDED_TRANSFER'].includes(session.state) && (
                  <div className="space-y-1.5">
                    <p className="text-[11px] text-[#64748B]">Your answer is graded automatically. Open-ended grades are model-assisted; code is not executed.</p>
                    <div className="flex flex-wrap gap-2 items-end">
                    <textarea
                      value={answerInput}
                      onChange={(e) => setAnswerInput(e.target.value)}
                      placeholder="Write your answer, reasoning or code..."
                      rows={3}
                      maxLength={6000}
                      className="flex-1 min-w-[180px] rounded-xl border border-[#E2E8F0] bg-white px-3 py-2 text-xs text-[#0F172A] focus:outline-none focus:ring-2 focus:ring-cyan-500/30 resize-y"
                    />
                    <button
                      onClick={() => handleNextSimulatorStep(answerInput)}
                      disabled={busy || !answerInput.trim()}
                      className="px-4 py-2 rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 text-white text-xs font-semibold disabled:opacity-50"
                    >
                      Submit & grade
                    </button>
                    </div>
                  </div>
                )}
              </div>
            )}

            {!session?.can_step && !busy && (config?.examples?.length ?? 0) > 0 && (
              <div className="flex flex-wrap gap-1.5">
                {config?.examples?.filter((example) => ['code_001', 'sci_002'].includes(example.task_id)).map((example) => (
                  <button key={example.id} type="button" onClick={() => handleAskQuestion(example.question, example.task_id)}
                    className="rounded-full px-2.5 py-1 border border-[#E2E8F0] bg-white text-[11px] text-[#475569] hover:text-[#0891B2]">
                    {example.label}
                  </button>
                ))}
              </div>
            )}
            <form
              onSubmit={(e) => {
                e.preventDefault();
                handleAskQuestion();
              }}
              className="flex items-center gap-2"
            >
              <input
                type="text"
                value={questionInput}
                onChange={(e) => setQuestionInput(e.target.value)}
                disabled={busy || Boolean(session?.can_step)}
                placeholder="Ask a coding or science question (e.g., How do I implement counting sort?)..."
                className="flex-1 rounded-xl border border-[#E2E8F0] bg-white px-3.5 py-2.5 text-sm text-[#0F172A] placeholder:text-[#64748B] focus:outline-none focus:ring-2 focus:ring-cyan-500/30"
              />
              <button
                type="submit"
                disabled={busy || Boolean(session?.can_step) || !questionInput.trim()}
                className="inline-flex items-center gap-1.5 px-4 py-2.5 rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 text-white text-xs sm:text-sm font-semibold shadow-sm hover:brightness-105 disabled:opacity-45 transition-all"
              >
                <Send className="w-3.5 h-3.5" />
                <span>Send</span>
              </button>
            </form>
          </div>
        </section>

        {/* RIGHT SIDEBAR: Assistance & Reward (Clean, Zero Technical Bloat) */}
        {rightOpen && (
          <aside className="w-full lg:w-[310px] shrink-0 rounded-2xl border border-[#E2E8F0] bg-white shadow-sm p-4 flex flex-col gap-4 lg:overflow-y-auto">
            <div className="flex items-center justify-between">
              <h2 className="text-xs font-bold uppercase tracking-wider text-[#64748B]">
                Assistance &amp; Reward
              </h2>
              <button
                onClick={() => setRightOpen(false)}
                title="Collapse Assistance & Reward"
                className="p-1 rounded-lg text-[#64748B] hover:text-[#0F172A] hover:bg-[#F1F5F9]"
              >
                <PanelRightClose className="w-4 h-4" />
              </button>
            </div>

            {/* SECTION A: Current Assistance */}
            <div className="space-y-2">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold text-[#0F172A]">Current Assistance</span>
                {panel?.current_assistance.op_cap !== null && panel?.current_assistance.op_cap !== undefined && (
                  <span className="text-[11px] font-medium text-[#64748B]">
                    Cap: L{panel.current_assistance.op_cap}
                  </span>
                )}
              </div>
              <div className="space-y-1.5">
                {(panel?.current_assistance.levels ?? [
                  { level: 0, label: 'Independent', active: false, completed: false, locked: false, lock_reason: null },
                  { level: 1, label: 'Reflective cue', active: false, completed: false, locked: false, lock_reason: null },
                  { level: 2, label: 'Conceptual hint', active: false, completed: false, locked: false, lock_reason: null },
                  { level: 3, label: 'Partial scaffold', active: false, completed: false, locked: false, lock_reason: null },
                  { level: 4, label: 'Complete solution', active: false, completed: false, locked: false, lock_reason: null },
                ]).map((row) => (
                  <div
                    key={row.level}
                    title={row.lock_reason ?? undefined}
                    className={`flex items-center justify-between px-3 py-1.5 rounded-lg border text-xs transition-all ${
                      row.active
                        ? 'bg-gradient-to-r from-cyan-500 to-blue-600 text-white border-transparent font-semibold shadow-xs'
                        : row.locked
                        ? 'bg-[#F8FAFC] border-[#E2E8F0] text-[#94A3B8] opacity-75'
                        : row.completed
                        ? 'bg-emerald-50 border-emerald-200 text-[#059669] font-medium'
                        : 'bg-[#F8FAFC] border-[#E2E8F0] text-[#475569]'
                    }`}
                  >
                    <span>
                      L{row.level} — {row.label}
                    </span>
                    {row.locked ? (
                      <Lock className="w-3.5 h-3.5 shrink-0" />
                    ) : row.active ? (
                      <span className="text-[10px] uppercase tracking-wide opacity-90">Active</span>
                    ) : row.completed ? (
                      <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />
                    ) : null}
                  </div>
                ))}
              </div>
            </div>

            {/* SECTION B: Why Assistance Changed */}
            <div className="space-y-1.5 pt-2 border-t border-[#E2E8F0]">
              <span className="text-xs font-semibold text-[#0F172A] block">
                Why Assistance Changed
              </span>
              <div className="rounded-xl bg-[#F8FAFC] border border-[#E2E8F0] p-2.5 space-y-1">
                {(panel?.why_changed ?? ['Ask a coding or science question to begin.']).map((line, idx) => (
                  <p key={idx} className="text-xs text-[#475569] leading-relaxed">
                    {line}
                  </p>
                ))}
              </div>
            </div>

            {/* SECTION C: Reward */}
            <div className="space-y-2 pt-2 border-t border-[#E2E8F0]">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold text-[#0F172A]">Reward</span>
                <span
                  className={`text-[11px] font-medium px-2 py-0.5 rounded-full ${
                    panel?.reward.is_recovery_extension
                      ? 'bg-amber-50 text-[#D97706] border border-amber-200'
                      : 'bg-[#F1F5F9] text-[#475569]'
                  }`}
                >
                  {panel?.reward.status ?? 'Pending'}
                </span>
              </div>

              <div className="grid grid-cols-2 gap-2 text-xs">
                <div className="rounded-xl bg-[#F8FAFC] border border-[#E2E8F0] p-2.5">
                  <div className="text-[11px] text-[#64748B]">Latest Task</div>
                  <div className="text-sm font-bold text-[#0F172A] mt-0.5">
                    {panel?.reward.latest_task_reward !== null && panel?.reward.latest_task_reward !== undefined
                      ? `${panel.reward.latest_task_reward >= 0 ? '+' : ''}${panel.reward.latest_task_reward.toFixed(3)}`
                      : 'Pending'}
                  </div>
                </div>
                <div className="rounded-xl bg-[#F8FAFC] border border-[#E2E8F0] p-2.5">
                  <div className="text-[11px] text-[#64748B]">Cumulative</div>
                  <div className="text-sm font-bold text-[#0891B2] mt-0.5">
                    {(panel?.reward.cumulative_reward ?? 0).toFixed(3)}
                  </div>
                </div>
              </div>

              <div className="rounded-xl bg-[#F8FAFC] border border-[#E2E8F0] p-2.5 grid grid-cols-2 gap-y-1 text-[11px]">
                <span className="text-[#64748B]">Success term:</span>
                <span className="text-right font-mono text-[#0F172A]">
                  {(panel?.reward.progress_term ?? 0).toFixed(2)}
                </span>
                <span className="text-[#64748B]">Assistance penalty:</span>
                <span className="text-right font-mono text-[#D97706]">
                  {(panel?.reward.takeover_term ?? 0).toFixed(2)}
                </span>
                <span className="text-[#64748B]">Full-assist penalty:</span>
                <span className="text-right font-mono text-[#DC2626]">
                  {(panel?.reward.full_assist_term ?? 0).toFixed(2)}
                </span>
                <span className="text-[#64748B]">Transfer term:</span>
                <span className="text-right font-mono text-[#059669]">
                  {(panel?.reward.transfer_term ?? 0).toFixed(2)}
                </span>
              </div>
            </div>

            {/* SECTION D: Assistance History */}
            <div className="space-y-1.5 pt-2 border-t border-[#E2E8F0]">
              <span className="text-xs font-semibold text-[#0F172A] block">
                Assistance History
              </span>
              {panel && panel.assistance_history.length > 0 ? (
                <div className="space-y-1 max-h-36 overflow-y-auto pr-1">
                  {panel.assistance_history.map((item, i) => (
                    <div
                      key={i}
                      className="flex items-center justify-between text-[11px] px-2.5 py-1.5 rounded-lg bg-[#F8FAFC] border border-[#E2E8F0]"
                    >
                      <span className="text-[#0F172A]">{item.label}</span>
                      <span
                        className={`w-2 h-2 rounded-full ${
                          item.success ? 'bg-[#059669]' : 'bg-[#DC2626]'
                        }`}
                      />
                    </div>
                  ))}
                </div>
              ) : (
                <p className="text-xs text-[#64748B]">No completed attempts yet.</p>
              )}
            </div>

            {/* SECTION E: Learning Progress (2 clean indicators) */}
            <div className="space-y-2.5 pt-2 border-t border-[#E2E8F0]">
              <span className="text-xs font-semibold text-[#0F172A] block">
                Learning Progress
              </span>
              <div className="space-y-2">
                <div>
                  <div className="flex justify-between text-[11px] mb-1">
                    <span className="text-[#475569]">Observable Coding knowledge</span>
                    <span className="font-mono font-semibold text-[#0F172A]">
                      {Math.round((panel?.learning_progress.coding ?? 0.5) * 100)}%
                    </span>
                  </div>
                  <div className="h-2 rounded-full bg-[#F1F5F9] overflow-hidden">
                    <div
                      className="h-full bg-gradient-to-r from-cyan-500 to-blue-600 transition-all duration-300"
                      style={{ width: `${Math.round((panel?.learning_progress.coding ?? 0.5) * 100)}%` }}
                    />
                  </div>
                </div>
                <div>
                  <div className="flex justify-between text-[11px] mb-1">
                    <span className="text-[#475569]">Observable Science knowledge</span>
                    <span className="font-mono font-semibold text-[#0F172A]">
                      {Math.round((panel?.learning_progress.science ?? 0.5) * 100)}%
                    </span>
                  </div>
                  <div className="h-2 rounded-full bg-[#F1F5F9] overflow-hidden">
                    <div
                      className="h-full bg-gradient-to-r from-violet-500 to-purple-600 transition-all duration-300"
                      style={{ width: `${Math.round((panel?.learning_progress.science ?? 0.5) * 100)}%` }}
                    />
                  </div>
                </div>
              </div>
            </div>

            {/* SECTION F: Transfer Result */}
            <div className="space-y-1 pt-2 border-t border-[#E2E8F0]">
              <span className="text-xs font-semibold text-[#0F172A] block">Transfer Result</span>
              <div className="rounded-xl bg-[#F8FAFC] border border-[#E2E8F0] px-3 py-2 flex items-center justify-between text-xs">
                <span className="text-[#475569]">
                  {panel?.transfer_result.assessed ? panel.transfer_result.label : 'Not assessed yet.'}
                </span>
                {panel?.transfer_result.assessed && panel.transfer_result.gain_pp !== null && (
                  <span
                    className={`font-mono font-semibold ${
                      panel.transfer_result.gain_pp >= 0 ? 'text-[#059669]' : 'text-[#DC2626]'
                    }`}
                  >
                    {panel.transfer_result.gain_pp >= 0 ? '+' : ''}
                    {panel.transfer_result.gain_pp} pp
                  </span>
                )}
              </div>
            </div>
          </aside>
        )}
      </div>
    </div>
  );
};
