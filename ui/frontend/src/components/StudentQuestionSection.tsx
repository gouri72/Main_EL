import React, { useState } from 'react';
import {
  AlertTriangle,
  Bot,
  CheckCircle2,
  Code2,
  Eraser,
  FlaskConical,
  HelpCircle,
  Lock,
  MessageSquare,
  Play,
  Send,
  Sparkles,
  User,
} from 'lucide-react';
import {
  AppConfig,
  QuestionSubmitResponse,
  RoleplayState,
} from '../types';

interface StudentQuestionSectionProps {
  config: AppConfig | null;
  questionText: string;
  selectedDomain: 'coding' | 'science';
  selectedOperation: 'understand_plan' | 'execute' | 'debug_verify' | 'explain';
  selectedDifficulty: 1 | 2 | 3;
  defaultProfile: string;
  defaultPolicy: string;
  busy: boolean;
  questionResult: QuestionSubmitResponse | null;
  roleplay: RoleplayState | null;
  roleplayBusy: boolean;
  onQuestionTextChange: (val: string) => void;
  onDomainChange: (d: 'coding' | 'science') => void;
  onOperationChange: (op: 'understand_plan' | 'execute' | 'debug_verify' | 'explain') => void;
  onDifficultyChange: (diff: 1 | 2 | 3) => void;
  onDefaultProfileChange: (p: string) => void;
  onDefaultPolicyChange: (pol: string) => void;
  onSubmitQuestion: (explicitTaskId?: string) => void;
  onClearQuestion: () => void;
  onSelectExample: (exId: string) => void;
  onRoleplayTurn: (action: 'attempt_unaided' | 'request_hint' | 'partial_progress' | 'solved' | 'still_stuck', note?: string) => void;
}

const OP_CAPS_LABEL: Record<string, string> = {
  understand_plan: 'Understand / Plan (Max L2)',
  execute: 'Execute (Max L4)',
  debug_verify: 'Debug / Verify (Max L3)',
  explain: 'Explain (Max L2)',
};

export const StudentQuestionSection: React.FC<StudentQuestionSectionProps> = ({
  config,
  questionText,
  selectedDomain,
  selectedOperation,
  selectedDifficulty,
  defaultProfile,
  defaultPolicy,
  busy,
  questionResult,
  roleplay,
  roleplayBusy,
  onQuestionTextChange,
  onDomainChange,
  onOperationChange,
  onDifficultyChange,
  onDefaultProfileChange,
  onDefaultPolicyChange,
  onSubmitQuestion,
  onClearQuestion,
  onSelectExample,
  onRoleplayTurn,
}) => {
  const [studentReply, setStudentReply] = useState('');

  return (
    <div className="space-y-5">
      {/* C. Student Question Input & Dataset Examples */}
      <section className="rounded-2xl border-2 border-cyan-500/75 neon-card-cyan p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2.5">
            <div className="w-9 h-9 rounded-xl bg-gradient-to-br from-cyan-500 to-blue-600 flex items-center justify-center shadow-sm">
              <MessageSquare className="w-5 h-5 text-white" />
            </div>
            <div>
              <h3 className="text-base font-bold text-slate-900">
                C. Student Question Interface &amp; Real Dataset Replay
              </h3>
              <p className="text-xs text-slate-600">
                Type a student question or select a dataset example to trigger validated hints (L0–L4) and synchronized Family A, B, C RL rollouts.
              </p>
            </div>
          </div>

          <span
            className={`px-3 py-1 rounded-full text-[11px] font-mono border font-semibold ${
              config?.execution_modes?.live_llm_available
                ? 'bg-emerald-50 border-emerald-300 text-emerald-800'
                : 'bg-slate-100 border-slate-300 text-slate-700'
            }`}
          >
            Live LLM: {config?.execution_modes?.live_llm_available ? 'Ready' : 'Off (Replay & CPU Sim)'}
          </span>
        </div>

        {/* Example Question Pills */}
        {config?.examples && config.examples.length > 0 && (
          <div className="flex flex-wrap items-center gap-1.5 text-xs">
            <span className="font-mono text-[11px] text-slate-500 font-semibold mr-1">
              Dataset Examples:
            </span>
            {config.examples.map((ex) => (
              <button
                key={ex.id}
                type="button"
                onClick={() => onSelectExample(ex.id)}
                className="px-3 py-1 rounded-full bg-white border border-slate-200 hover:border-cyan-500 hover:bg-cyan-50 text-slate-800 font-medium text-[11px] transition-all shadow-xs"
              >
                {ex.label}
              </button>
            ))}
          </div>
        )}

        {/* Multiline Input */}
        <textarea
          rows={3}
          value={questionText}
          onChange={(e) => onQuestionTextChange(e.target.value)}
          placeholder="Type a student question, e.g.: How do I implement counting sort in Python?"
          className="w-full rounded-xl border border-slate-300 bg-white px-4 py-3 text-sm text-slate-900 focus:outline-none focus:ring-2 focus:ring-cyan-500/50 focus:border-cyan-500 shadow-xs"
        />

        {/* D. Question Metadata & Domain / Operation Controls */}
        <div className="rounded-xl bg-white/95 border border-slate-200 p-3.5 space-y-3">
          <div className="text-[11px] font-mono uppercase tracking-wider text-slate-500 font-semibold">
            D. Question Metadata &amp; Operation / Policy Controls
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-2.5 text-xs font-mono">
            <label className="space-y-1">
              <span className="text-[10px] text-slate-500 block">Domain</span>
              <select
                aria-label="Student Question Domain"
                value={selectedDomain}
                onChange={(e) => onDomainChange(e.target.value as 'coding' | 'science')}
                className="w-full rounded-lg bg-slate-50 border border-slate-200 px-2.5 py-2 text-cyan-800 font-semibold"
              >
                <option value="coding">Coding (MBPP Python)</option>
                <option value="science">Science (SciFact Claim)</option>
              </select>
            </label>

            <label className="space-y-1">
              <span className="text-[10px] text-slate-500 block">Cognitive Operation (Cap)</span>
              <select
                aria-label="Cognitive Operation"
                value={selectedOperation}
                onChange={(e) =>
                  onOperationChange(e.target.value as 'understand_plan' | 'execute' | 'debug_verify' | 'explain')
                }
                className="w-full rounded-lg bg-slate-50 border border-slate-200 px-2.5 py-2 text-purple-800 font-semibold"
              >
                {Object.entries(OP_CAPS_LABEL).map(([opId, label]) => (
                  <option key={opId} value={opId}>
                    {label}
                  </option>
                ))}
              </select>
            </label>

            <label className="space-y-1">
              <span className="text-[10px] text-slate-500 block">Difficulty Bin</span>
              <select
                aria-label="Difficulty"
                value={selectedDifficulty}
                onChange={(e) => onDifficultyChange(Number(e.target.value) as 1 | 2 | 3)}
                className="w-full rounded-lg bg-slate-50 border border-slate-200 px-2.5 py-2 text-slate-800 font-semibold"
              >
                <option value={1}>1 — Easy</option>
                <option value={2}>2 — Medium</option>
                <option value={3}>3 — Hard</option>
              </select>
            </label>

            <label className="space-y-1">
              <span className="text-[10px] text-slate-500 block">Default Learner Profile (A/B/C)</span>
              <select
                aria-label="Learner Profile"
                value={defaultProfile}
                onChange={(e) => onDefaultProfileChange(e.target.value)}
                className="w-full rounded-lg bg-slate-50 border border-slate-200 px-2.5 py-2 text-slate-800 font-semibold"
              >
                {(config?.profiles ?? []).map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.name} ({p.mastery}/{p.dependence})
                  </option>
                ))}
              </select>
            </label>

            <label className="space-y-1">
              <span className="text-[10px] text-slate-500 block">Default Routing Policy</span>
              <select
                aria-label="Routing Policy"
                value={defaultPolicy}
                onChange={(e) => onDefaultPolicyChange(e.target.value)}
                className="w-full rounded-lg bg-slate-50 border border-slate-200 px-2.5 py-2 text-emerald-800 font-semibold"
              >
                {(config?.policies ?? []).map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.name}
                  </option>
                ))}
              </select>
            </label>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                disabled={busy || !questionText.trim()}
                onClick={() => onSubmitQuestion()}
                className="inline-flex items-center gap-1.5 px-5 py-2 rounded-full bg-gradient-to-r from-cyan-500 to-blue-600 text-white text-xs font-semibold shadow-md hover:brightness-105 disabled:opacity-50"
              >
                <Send className="w-3.5 h-3.5" />
                <span>{busy ? 'Evaluating...' : 'Submit Question'}</span>
              </button>

              <button
                type="button"
                disabled={busy || !questionText.trim()}
                onClick={() => onSubmitQuestion()}
                className="inline-flex items-center gap-1.5 px-4 py-2 rounded-full border border-purple-300 bg-purple-50 text-purple-800 text-xs font-semibold hover:bg-purple-100 disabled:opacity-50"
              >
                <Play className="w-3.5 h-3.5 fill-current" />
                <span>Run Simulation</span>
              </button>

              <button
                type="button"
                onClick={onClearQuestion}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-full border border-slate-300 bg-white text-slate-700 text-xs font-medium hover:bg-slate-50"
              >
                <Eraser className="w-3.5 h-3.5" />
                <span>Clear Question</span>
              </button>
            </div>

            {questionResult && (
              <div className="flex flex-wrap items-center gap-1.5 text-[11px] font-mono">
                {questionResult.question_mode === 'MODE_A_DATASET_REPLAY' ? (
                  <span className="inline-flex items-center gap-1 px-3 py-1 rounded-full bg-emerald-50 border border-emerald-300 text-emerald-800 font-semibold">
                    <CheckCircle2 className="w-3.5 h-3.5" />
                    <span>
                      MODE A: DATASET REPLAY ({questionResult.matched_task?.task_id})
                    </span>
                  </span>
                ) : (
                  <span className="inline-flex items-center gap-1 px-3 py-1 rounded-full bg-amber-50 border border-amber-300 text-amber-900 font-semibold">
                    <AlertTriangle className="w-3.5 h-3.5" />
                    <span>MODE B: CUSTOM QUESTION (Live LLM: Off)</span>
                  </span>
                )}
              </div>
            )}
          </div>
        </div>

        {/* Mode B Honest Custom-Question Handling Notice & Suggested Real Tasks */}
        {questionResult?.question_mode === 'MODE_B_CUSTOM_QUESTION' && (
          <div className="rounded-xl bg-amber-50 border-2 border-amber-300 p-4 space-y-3">
            <div className="flex items-start gap-2.5 text-xs text-amber-950">
              <AlertTriangle className="w-4 h-4 text-amber-600 mt-0.5 shrink-0" />
              <div className="space-y-1">
                <div className="font-bold">
                  Custom Question Detected — Live Qwen Inference Is Unavailable (Live LLM: Off)
                </div>
                <p className="text-slate-700 leading-relaxed">{questionResult.notice}</p>
              </div>
            </div>
            {questionResult.suggested_tasks.length > 0 && (
              <div className="space-y-1.5">
                <div className="text-[11px] font-mono font-semibold text-amber-900">
                  Switch to a recorded dataset task (Mode A Replay) instead:
                </div>
                <div className="grid grid-cols-1 md:grid-cols-3 gap-2">
                  {questionResult.suggested_tasks.map((st) => (
                    <button
                      key={st.task_id}
                      onClick={() => {
                        onQuestionTextChange(st.prompt_preview);
                        onDomainChange(st.domain);
                        onSubmitQuestion(st.task_id);
                      }}
                      className="text-left rounded-xl bg-white border border-amber-200 hover:border-cyan-500 p-2.5 text-xs transition-all shadow-xs"
                    >
                      <div className="font-mono font-bold text-cyan-700 flex items-center justify-between">
                        <span>{st.task_id}</span>
                        <span>{st.domain} · D{st.difficulty}</span>
                      </div>
                      <div className="text-[11px] text-slate-600 line-clamp-2 mt-1">
                        {st.prompt_preview}
                      </div>
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}

        {/* Mode A Matched Dataset Metadata Strip */}
        {questionResult?.question_mode === 'MODE_A_DATASET_REPLAY' && questionResult.matched_task && (
          <div className="rounded-xl bg-white border border-emerald-200 px-4 py-2.5 flex flex-wrap items-center justify-between gap-2 text-xs">
            <div className="flex flex-wrap items-center gap-2">
              {questionResult.domain === 'coding' ? (
                <Code2 className="w-4 h-4 text-cyan-600" />
              ) : (
                <FlaskConical className="w-4 h-4 text-purple-600" />
              )}
              <span className="font-semibold text-slate-900">{questionResult.match_reason}</span>
              <span className="font-mono text-[11px] text-slate-500">
                Dataset prompt: &ldquo;{questionResult.matched_task.prompt.slice(0, 110)}
                {questionResult.matched_task.prompt.length > 110 ? '...' : ''}&rdquo;
              </span>
            </div>
            <span className="text-[11px] font-mono px-2.5 py-0.5 rounded-full bg-emerald-50 text-emerald-800 border border-emerald-200">
              Transfer variant: {questionResult.matched_task.transfer_task_id ?? 'none'}
            </span>
          </div>
        )}
      </section>

      {/* Conversational Student-Assistant Role-Play Card (when Mode A matched) */}
      {roleplay && (
        <section className="rounded-2xl border-2 border-purple-500/70 neon-card-purple p-5 space-y-3.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-purple-500 to-fuchsia-600 flex items-center justify-center">
                <Bot className="w-4 h-4 text-white" />
              </div>
              <div>
                <h3 className="text-sm font-bold text-slate-900">
                  Interactive Student–Assistant Role-Play ({roleplay.task_id} · Route: {roleplay.route})
                </h3>
                <p className="text-[11px] text-slate-600">{roleplay.grading_disclaimer}</p>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2 text-[11px] font-mono">
              <span className="px-2.5 py-0.5 rounded-full bg-white border border-slate-200 text-slate-700">
                Level: <strong>L{roleplay.current_level}</strong> / Cap L{roleplay.op_cap}
              </span>
              <span className="px-2.5 py-0.5 rounded-full bg-cyan-50 border border-cyan-200 text-cyan-800">
                K({roleplay.domain})={roleplay.observable_knowledge.domain_k.toFixed(3)}
              </span>
              <span className="px-2.5 py-0.5 rounded-full bg-purple-50 border border-purple-200 text-purple-800">
                Op K={roleplay.observable_knowledge.op_k.toFixed(3)}
              </span>
            </div>
          </div>

          {/* Conversation Log */}
          <div className="rounded-xl bg-white border border-slate-200 p-3.5 space-y-2.5 max-h-64 overflow-y-auto">
            {roleplay.messages.map((msg, i) => (
              <div
                key={i}
                className={`rounded-xl p-3 text-xs border ${
                  msg.role === 'student'
                    ? 'bg-cyan-50/70 border-cyan-200 ml-0 sm:mr-10'
                    : msg.role === 'system'
                    ? 'bg-slate-50 border-slate-200 text-slate-600 font-mono text-[11px]'
                    : 'bg-emerald-50/60 border-emerald-200 ml-0 sm:ml-10'
                }`}
              >
                <div className="font-mono text-[10px] font-bold uppercase tracking-wider mb-1 flex items-center gap-1.5 text-slate-700">
                  {msg.role === 'student' ? (
                    <User className="w-3 h-3 text-cyan-700" />
                  ) : msg.role === 'assistant' ? (
                    <Sparkles className="w-3 h-3 text-emerald-700" />
                  ) : (
                    <HelpCircle className="w-3 h-3 text-slate-500" />
                  )}
                  <span>{msg.title}</span>
                </div>
                <pre className="whitespace-pre-wrap font-sans text-slate-800 leading-relaxed">
                  {msg.text}
                </pre>
              </div>
            ))}
          </div>

          {/* Interactive Turn Controls */}
          {!roleplay.completed ? (
            <div className="space-y-2">
              <div className="flex flex-col sm:flex-row gap-2">
                <input
                  type="text"
                  value={studentReply}
                  onChange={(e) => setStudentReply(e.target.value)}
                  placeholder="Optional: type your code outline or thoughts before clicking an action below (not auto-graded)..."
                  className="flex-1 rounded-full border border-slate-300 bg-white px-4 py-1.5 text-xs text-slate-800 focus:outline-none focus:border-purple-500"
                />
              </div>
              <div className="flex flex-wrap items-center gap-2 text-xs">
                {roleplay.current_level === 0 && (
                  <button
                    disabled={roleplayBusy || roleplay.at_op_cap}
                    onClick={() => {
                      onRoleplayTurn('attempt_unaided', studentReply);
                      setStudentReply('');
                    }}
                    className="px-3.5 py-1.5 rounded-full bg-amber-50 border border-amber-300 text-amber-900 font-semibold hover:bg-amber-100 disabled:opacity-40"
                  >
                    Attempted Unaided &rarr; Need Hint (L1)
                  </button>
                )}

                <button
                  disabled={roleplayBusy || roleplay.at_op_cap}
                  onClick={() => {
                    onRoleplayTurn('partial_progress', studentReply);
                    setStudentReply('');
                  }}
                  className="inline-flex items-center gap-1 px-3.5 py-1.5 rounded-full bg-white border border-purple-300 text-purple-800 font-semibold hover:bg-purple-50 disabled:opacity-40"
                >
                  {roleplay.at_op_cap && <Lock className="w-3 h-3" />}
                  <span>
                    {roleplay.at_op_cap
                      ? `Cap Reached (Max L${roleplay.op_cap})`
                      : `Still Need Next Step (Escalate to L${roleplay.current_level + 1})`}
                  </span>
                </button>

                <button
                  disabled={roleplayBusy}
                  onClick={() => {
                    onRoleplayTurn('solved', studentReply);
                    setStudentReply('');
                  }}
                  className="inline-flex items-center gap-1 px-4 py-1.5 rounded-full bg-gradient-to-r from-emerald-500 to-teal-600 text-white font-semibold shadow-sm hover:brightness-105 disabled:opacity-50"
                >
                  <CheckCircle2 className="w-3.5 h-3.5" />
                  <span>Solved Independently / Understood!</span>
                </button>
              </div>
            </div>
          ) : (
            <div className="rounded-xl bg-emerald-50 border border-emerald-300 px-4 py-2.5 text-xs text-emerald-900 font-medium flex flex-wrap items-center justify-between gap-2">
              <span>
                Turn completed! KnowledgeEstimator updated observable knowledge (K={roleplay.observable_knowledge.op_k.toFixed(3)}) without leaking hidden variables.
              </span>
              <button
                onClick={() => onSubmitQuestion(roleplay.task_id)}
                className="px-3 py-1 rounded-full bg-white border border-emerald-400 text-emerald-800 font-mono text-[11px] hover:bg-emerald-100"
              >
                Restart Conversation
              </button>
            </div>
          )}
        </section>
      )}
    </div>
  );
};
