import React, { useEffect, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  ChevronRight,
  Lock,
  Pause,
  Play,
  RotateCcw,
  SkipBack,
  SkipForward,
  Sparkles,
  XCircle,
} from 'lucide-react';
import {
  ColabReplayBundle,
  LlmInspectResponse,
  TaskCatalogItem,
} from '../types';

interface HintLoraLabViewProps {
  replay: ColabReplayBundle | null;
}

const formatVal = (v: any) => (v === null || v === undefined ? '—' : typeof v === 'string' ? v : JSON.stringify(v, null, 2));

export const HintLoraLabView: React.FC<HintLoraLabViewProps> = ({ replay }) => {
  const [tasks, setTasks] = useState<TaskCatalogItem[]>([]);
  const [domainFilter, setDomainFilter] = useState<'all' | 'coding' | 'science'>('all');
  const [selectedTaskId, setSelectedTaskId] = useState<string>('code_001');
  const [selectedOp, setSelectedOp] = useState<string>('execute');
  const [selectedLevel, setSelectedLevel] = useState<number>(2);
  const [inspectData, setInspectData] = useState<LlmInspectResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [viewMode, setViewMode] = useState<'workspace' | 'shards_split' | 'base_vs_lora'>('workspace');

  const [activeStageIdx, setActiveStageIdx] = useState<number>(4);
  const [stagePlaying, setStagePlaying] = useState<boolean>(false);

  useEffect(() => {
    fetch('/api/tasks?limit=300')
      .then((r) => r.json())
      .then((d) => setTasks(d.tasks ?? []))
      .catch(() => {});
  }, []);

  useEffect(() => {
    setLoading(true);
    fetch(`/api/llm/inspect?task_id=${encodeURIComponent(selectedTaskId)}&op=${encodeURIComponent(selectedOp)}&level=${selectedLevel}`)
      .then((r) => r.json())
      .then((d: LlmInspectResponse) => {
        setInspectData(d);
        if (d.task?.available_ops && !d.task.available_ops.includes(selectedOp)) {
          setSelectedOp(d.task.available_ops[0] ?? 'execute');
        }
      })
      .catch(() => {})
      .finally(() => setLoading(false));
  }, [selectedTaskId, selectedOp, selectedLevel]);

  const stages = inspectData?.pipeline_stages ?? [];
  const activeStage = stages[activeStageIdx] ?? null;

  useEffect(() => {
    if (!stagePlaying || stages.length === 0) return;
    const t = setInterval(() => {
      setActiveStageIdx((p) => {
        if (p + 1 >= stages.length) {
          setStagePlaying(false);
          return p;
        }
        return p + 1;
      });
    }, 1050);
    return () => clearInterval(t);
  }, [stagePlaying, stages.length]);

  const filteredTasks = tasks.filter((t) => domainFilter === 'all' || t.domain === domainFilter);

  return (
    <div className="max-w-7xl mx-auto pt-24 pb-16 px-4 space-y-5">
      {/* Compact Header & Clear Model View Switcher */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-3">
        <div>
          <div className="flex flex-wrap items-center gap-2 text-[11px] font-mono mb-1">
            <span className="px-2.5 py-0.5 rounded-full bg-emerald-50 border border-emerald-200 text-emerald-800 font-semibold">
              Colab v2 Replay · Qwen/Qwen3-0.6B (Prompt v8)
            </span>
            <span className="px-2.5 py-0.5 rounded-full bg-slate-100 border border-slate-200 text-slate-600">
              Live LLM: {inspectData?.live_llm_available ? 'Ready' : 'Off (Replay Archive)'}
            </span>
          </div>
          <h2 className="text-2xl font-bold text-slate-900">Hint &amp; LoRA Lab</h2>
        </div>

        <div className="flex items-center gap-1 p-1 rounded-full bg-slate-100 border border-slate-200 text-xs font-medium self-start">
          {[
            { id: 'workspace', label: 'Notebook Replay Workspace' },
            { id: 'shards_split', label: 'Shards & Data Split' },
            { id: 'base_vs_lora', label: 'Base vs LoRA Evaluation' },
          ].map((v) => (
            <button
              key={v.id}
              onClick={() => setViewMode(v.id as typeof viewMode)}
              className={`px-3.5 py-1.5 rounded-full transition-all ${
                viewMode === v.id
                  ? 'bg-gradient-to-r from-cyan-500 to-blue-600 text-white font-semibold shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              {v.label}
            </button>
          ))}
        </div>
      </div>

      {/* VIEW 1: SPLIT-VIEW 3-COLUMN WORKSPACE + FOCUSED 14-STAGE INSPECTOR */}
      {viewMode === 'workspace' && (
        <div className="space-y-4">
          {/* Split-View 3 Columns: LEFT Config | CENTER Prompt & Hint | RIGHT Validator & History */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
            {/* LEFT: Task, Operation, Level Configuration */}
            <aside className="lg:col-span-3 rounded-2xl border border-slate-200 bg-white p-4 shadow-xs space-y-3.5">
              <div className="text-xs font-bold uppercase tracking-wider text-slate-500">
                1. Question &amp; Level Setup
              </div>

              <div className="space-y-1">
                <label className="text-[11px] font-semibold text-slate-700 block">Domain Filter</label>
                <select
                  aria-label="Filter Domain"
                  value={domainFilter}
                  onChange={(e) => setDomainFilter(e.target.value as typeof domainFilter)}
                  className="w-full rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs font-mono"
                >
                  <option value="all">All Base Tasks (300)</option>
                  <option value="coding">Coding (150 MBPP)</option>
                  <option value="science">Science (150 SciFact)</option>
                </select>
              </div>

              <div className="space-y-1">
                <label className="text-[11px] font-semibold text-slate-700 block">Dataset Task</label>
                <select
                  aria-label="Select Task"
                  value={selectedTaskId}
                  onChange={(e) => setSelectedTaskId(e.target.value)}
                  className="w-full rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs font-mono text-cyan-800 font-semibold"
                >
                  {filteredTasks.map((t) => (
                    <option key={t.task_id} value={t.task_id}>
                      {t.task_id} ({t.domain}, D{t.difficulty}) — {t.prompt_preview.slice(0, 28)}
                    </option>
                  ))}
                </select>
              </div>

              <div className="space-y-1">
                <label className="text-[11px] font-semibold text-slate-700 block">Operation</label>
                <select
                  aria-label="Select Operation"
                  value={selectedOp}
                  onChange={(e) => setSelectedOp(e.target.value)}
                  className="w-full rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs font-mono text-purple-800 font-semibold"
                >
                  {(inspectData?.task.available_ops ?? ['understand_plan', 'execute', 'debug_verify', 'explain']).map((op) => (
                    <option key={op} value={op}>{op}</option>
                  ))}
                </select>
              </div>

              <div className="space-y-1.5">
                <label className="text-[11px] font-semibold text-slate-700 block">
                  Assistance Level (Op Cap = L{inspectData?.task.op_cap ?? 4})
                </label>
                <div className="grid grid-cols-5 gap-1 font-mono text-xs">
                  {[0, 1, 2, 3, 4].map((lv) => {
                    const blocked = inspectData ? lv > inspectData.task.op_cap : false;
                    return (
                      <button
                        key={lv}
                        onClick={() => setSelectedLevel(lv)}
                        className={`py-1.5 rounded-lg border flex items-center justify-center gap-0.5 font-semibold ${
                          selectedLevel === lv
                            ? 'bg-gradient-to-r from-cyan-500 to-blue-600 text-white border-transparent'
                            : blocked
                            ? 'bg-slate-100 border-slate-200 text-slate-400'
                            : 'bg-slate-50 border-slate-200 text-slate-700 hover:border-cyan-400'
                        }`}
                      >
                        {blocked && <Lock className="w-2.5 h-2.5" />}
                        <span>L{lv}</span>
                      </button>
                    );
                  })}
                </div>
              </div>

              {inspectData && (
                <div className="rounded-xl bg-slate-50 border border-slate-200 p-3 text-[11px] space-y-1">
                  <div className="font-mono text-slate-500">Task Prompt</div>
                  <p className="text-slate-700 line-clamp-5 leading-relaxed">{inspectData.task.prompt}</p>
                </div>
              )}
            </aside>

            {/* CENTER: Assembled v8 Prompt & Recorded Hint Output */}
            <main className="lg:col-span-5 rounded-2xl border border-slate-200 bg-white p-4 shadow-xs space-y-3.5">
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-bold uppercase tracking-wider text-slate-500">
                  2. Assembled Prompt (v8) &amp; Hint Output
                </span>
                {loading && <span className="text-[11px] font-mono text-cyan-600">Loading...</span>}
              </div>

              {inspectData && (
                <>
                  <div className="flex flex-wrap gap-1.5 text-[10px] font-mono">
                    <span className="px-2 py-0.5 rounded-full bg-slate-100 border border-slate-200 text-slate-700">
                      Rev: {inspectData.model_revision.slice(0, 10)}
                    </span>
                    <span className="px-2 py-0.5 rounded-full bg-emerald-50 border border-emerald-200 text-emerald-800 font-semibold">
                      Source: {inspectData.final_hint.source}
                    </span>
                    {inspectData.task.science_l2_abstract_stripped && (
                      <span className="px-2 py-0.5 rounded-full bg-amber-50 border border-amber-200 text-amber-800">
                        Science L2: Abstract Stripped
                      </span>
                    )}
                    {selectedLevel === 4 && (
                      <span className="px-2 py-0.5 rounded-full bg-rose-50 border border-rose-200 text-rose-800">
                        L4 Answer-Conditioned
                      </span>
                    )}
                  </div>

                  <div className="rounded-xl bg-slate-50 border border-slate-200 p-3 space-y-1.5">
                    <div className="text-[10px] font-mono uppercase text-slate-500 font-semibold">
                      System &amp; User Prompt Sent to Qwen/Qwen3-0.6B
                    </div>
                    <pre className="text-[11px] font-mono text-slate-800 whitespace-pre-wrap max-h-56 overflow-y-auto leading-relaxed">
                      {`[SYSTEM]\n${inspectData.attempts_trace[0]?.system_prompt ?? ' Careful tutor system prompt...'}\n\n[USER]\n${
                        inspectData.attempts_trace[0]?.user_prompt ?? inspectData.task.prompt
                      }`}
                    </pre>
                  </div>

                  <div className="rounded-xl border-2 border-emerald-500/70 neon-card-emerald p-3.5 space-y-1.5">
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-bold text-slate-900">
                        Final Recorded Hint (L{selectedLevel})
                      </span>
                      {selectedLevel > inspectData.task.op_cap && (
                        <span className="text-[10px] font-mono text-amber-800 bg-amber-100 border border-amber-300 px-2 py-0.5 rounded-full">
                          Present in Bank ≠ Policy Permitted
                        </span>
                      )}
                    </div>
                    <pre className="text-xs text-slate-800 whitespace-pre-wrap font-sans leading-relaxed max-h-40 overflow-y-auto">
                      {inspectData.final_hint.text}
                    </pre>
                  </div>
                </>
              )}
            </main>

            {/* RIGHT: Validator Inspection & Recorded Generation History */}
            <aside className="lg:col-span-4 rounded-2xl border border-slate-200 bg-white p-4 shadow-xs space-y-3.5">
              <div className="text-xs font-bold uppercase tracking-wider text-slate-500">
                3. Validator &amp; Generation History
              </div>

              {inspectData && (
                <div className="space-y-3 max-h-[430px] overflow-y-auto pr-1">
                  {inspectData.is_handwritten ? (
                    <div className="rounded-xl bg-slate-50 border border-slate-200 p-3 text-xs text-slate-700">
                      Handwritten priority entry from <code className="font-mono">data/hints_handwritten.jsonl</code>.
                    </div>
                  ) : (
                    inspectData.attempts_trace.map((att) => (
                      <div key={att.attempt} className="rounded-xl border border-slate-200 bg-slate-50/70 p-3 space-y-2 text-xs">
                        <div className="flex items-center justify-between font-mono text-[11px]">
                          <span className="font-bold text-slate-800">
                            Attempt {att.attempt} (T={att.temperature}, max={att.max_new_tokens})
                          </span>
                          {att.validator ? (
                            <span
                              className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full border ${
                                att.accepted
                                  ? 'bg-emerald-50 text-emerald-800 border-emerald-200'
                                  : 'bg-rose-50 text-rose-700 border-rose-200'
                              }`}
                            >
                              {att.accepted ? <CheckCircle2 className="w-3 h-3" /> : <XCircle className="w-3 h-3" />}
                              <span>{att.accepted ? 'Accepted' : 'Rejected'}</span>
                            </span>
                          ) : (
                            <span className="text-slate-400">Not recorded in cache</span>
                          )}
                        </div>

                        {att.cleaned_text && (
                          <pre className="text-[11px] font-mono bg-white border border-slate-200 rounded p-2 whitespace-pre-wrap text-slate-800">
                            {att.cleaned_text}
                          </pre>
                        )}

                        {att.validator?.compliance_checks && (
                          <div className="space-y-1 text-[10px] font-mono">
                            <div className="text-slate-500 uppercase">Checks</div>
                            <div className="flex flex-wrap gap-1">
                              {[...att.validator.compliance_checks, ...(att.validator.leakage_checks ?? [])].map((c) => (
                                <span
                                  key={c.check}
                                  title={c.detail}
                                  className={`px-1.5 py-0.5 rounded border ${
                                    c.passed
                                      ? 'bg-emerald-50 border-emerald-200 text-emerald-800'
                                      : 'bg-rose-50 border-rose-300 text-rose-800 font-semibold'
                                  }`}
                                >
                                  {c.passed ? '✓' : '✗'} {c.check}
                                </span>
                              ))}
                            </div>
                          </div>
                        )}

                        {att.retry_feedback && (
                          <div className="text-[10px] font-mono bg-amber-50 border border-amber-200 rounded p-2 text-amber-900">
                            Retry Feedback: {att.retry_feedback}
                          </div>
                        )}
                      </div>
                    ))
                  )}
                </div>
              )}
            </aside>
          </div>

          {/* Focused Single-Stage 14-Step Generation Inspector */}
          <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-xs space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-bold text-slate-900">
                  14-Stage Hint Pipeline Inspector (Single-Stage Focus)
                </h3>
                <p className="text-xs text-slate-500">Click any stage to inspect exact input, output, rule, and source file.</p>
              </div>
              <div className="flex items-center gap-1.5">
                <button
                  onClick={() => { setStagePlaying(false); setActiveStageIdx((i) => Math.max(0, i - 1)); }}
                  disabled={activeStageIdx <= 0}
                  className="p-1.5 rounded-full border border-slate-200 text-slate-700 hover:bg-slate-50 disabled:opacity-40"
                >
                  <SkipBack className="w-3.5 h-3.5" />
                </button>
                <button
                  onClick={() => {
                    if (activeStageIdx + 1 >= stages.length) setActiveStageIdx(0);
                    setStagePlaying(!stagePlaying);
                  }}
                  className="inline-flex items-center gap-1 px-3 py-1 rounded-full bg-gradient-to-r from-cyan-500 to-blue-600 text-white text-xs font-semibold"
                >
                  {stagePlaying ? <Pause className="w-3 h-3" /> : <Play className="w-3 h-3 fill-current" />}
                  <span>{stagePlaying ? 'Pause' : 'Play'}</span>
                </button>
                <button
                  onClick={() => { setStagePlaying(false); setActiveStageIdx((i) => Math.min(Math.max(0, stages.length - 1), i + 1)); }}
                  disabled={activeStageIdx + 1 >= stages.length}
                  className="p-1.5 rounded-full border border-slate-200 text-slate-700 hover:bg-slate-50 disabled:opacity-40"
                >
                  <SkipForward className="w-3.5 h-3.5" />
                </button>
                <button
                  onClick={() => { setStagePlaying(false); setActiveStageIdx(0); }}
                  className="p-1.5 rounded-full border border-slate-200 text-slate-700 hover:bg-slate-50"
                >
                  <RotateCcw className="w-3.5 h-3.5" />
                </button>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-1.5">
              {stages.map((st, idx) => (
                <React.Fragment key={st.id}>
                  <button
                    onClick={() => { setStagePlaying(false); setActiveStageIdx(idx); }}
                    className={`px-2.5 py-1 rounded-full text-[11px] font-mono border transition-all ${
                      idx === activeStageIdx
                        ? 'bg-gradient-to-r from-cyan-500 to-blue-600 text-white border-transparent font-semibold shadow-xs'
                        : idx < activeStageIdx
                        ? 'bg-cyan-50 text-cyan-800 border-cyan-300'
                        : 'bg-slate-50 text-slate-700 border-slate-200 hover:border-cyan-400'
                    }`}
                  >
                    {st.index}. {st.label}
                  </button>
                  {idx < stages.length - 1 && (
                    <ChevronRight className={`w-3 h-3 ${idx < activeStageIdx ? 'text-cyan-600' : 'text-slate-300'}`} />
                  )}
                </React.Fragment>
              ))}
            </div>

            {activeStage && (
              <div className="rounded-xl bg-slate-50 border border-slate-200 p-4 space-y-2.5 text-xs">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="font-bold text-slate-900">
                    Stage {activeStage.index}: {activeStage.label} — <span className="font-normal text-slate-700">{activeStage.summary}</span>
                  </div>
                  <div className="flex items-center gap-2 font-mono text-[11px]">
                    <span className="px-2 py-0.5 rounded-full bg-white border border-slate-200 text-slate-700">
                      Status: {activeStage.status}
                    </span>
                    <span className="px-2.5 py-0.5 rounded-full bg-purple-50 border border-purple-200 text-purple-800">
                      {activeStage.source_function}
                    </span>
                  </div>
                </div>
                <div className="grid grid-cols-1 md:grid-cols-3 gap-2.5 font-mono text-[11px]">
                  <div className="rounded-lg bg-white border border-slate-200 p-2.5">
                    <div className="text-[10px] text-slate-500 uppercase mb-1">Actual Input</div>
                    <pre className="whitespace-pre-wrap text-slate-800 max-h-32 overflow-y-auto">{formatVal(activeStage.input_data)}</pre>
                  </div>
                  <div className="rounded-lg bg-white border border-slate-200 p-2.5">
                    <div className="text-[10px] text-slate-500 uppercase mb-1">Actual Output</div>
                    <pre className="whitespace-pre-wrap text-cyan-800 max-h-32 overflow-y-auto">{formatVal(activeStage.output_data)}</pre>
                  </div>
                  <div className="rounded-lg bg-white border border-slate-200 p-2.5 space-y-1.5">
                    <div>
                      <div className="text-[10px] text-slate-500 uppercase">Applicable Rule / Algorithm</div>
                      <div className="text-slate-800">{activeStage.algorithm}</div>
                    </div>
                    <div className="border-t border-slate-100 pt-1">
                      <div className="text-[10px] text-slate-500 uppercase">Next Stage Payload</div>
                      <div className="text-emerald-800">{formatVal(activeStage.next_stage_data)}</div>
                    </div>
                  </div>
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      {/* VIEW 2: SHARDS & DATASET SPLIT */}
      {viewMode === 'shards_split' && replay && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
          <div className="rounded-2xl border border-slate-200 bg-white p-5 space-y-4 shadow-xs">
            <h3 className="text-base font-bold text-slate-900">Colab Generation Shards (4,060 Hint Records)</h3>
            <table className="w-full text-xs font-mono text-left">
              <thead>
                <tr className="border-b border-slate-200 text-slate-500">
                  <th className="py-2">Shard</th><th className="py-2">Records</th><th className="py-2">Violations</th><th className="py-2">Recovered</th><th className="py-2">Fallback</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {replay.colab_generation.shards.map((s) => (
                  <tr key={s.shard}>
                    <td className="py-2 font-bold text-slate-900">{s.shard}</td>
                    <td className="py-2">{s.records}</td>
                    <td className="py-2 text-rose-600">{s.violations}</td>
                    <td className="py-2 text-emerald-700">{s.recovered}</td>
                    <td className="py-2 text-amber-700">{s.fallback}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="rounded-2xl border border-slate-200 bg-white p-5 space-y-4 shadow-xs">
            <h3 className="text-base font-bold text-slate-900">Group-Aware SFT Split (Seed 42 · Retained 2,950)</h3>
            <div className="grid grid-cols-3 gap-2.5 text-center font-mono text-xs">
              <div className="p-3 rounded-xl bg-slate-50 border border-slate-200">
                <div className="text-slate-500">Train</div><div className="text-lg font-bold text-slate-900">2,043</div><div className="text-[10px]">208 tasks · 188 groups</div>
              </div>
              <div className="p-3 rounded-xl bg-slate-50 border border-slate-200">
                <div className="text-slate-500">Dev</div><div className="text-lg font-bold text-slate-900">427</div><div className="text-[10px]">46 tasks · 40 groups</div>
              </div>
              <div className="p-3 rounded-xl bg-slate-50 border border-slate-200">
                <div className="text-slate-500">Test</div><div className="text-lg font-bold text-slate-900">480</div><div className="text-[10px]">46 tasks · 40 groups</div>
              </div>
            </div>
            <p className="text-xs text-slate-600">
              Excluded: 73 fallbacks, 2 invalid handwritten hints, 977 same-task-level duplicates, 58 duplicate-target-cap records. Coding Jaccard threshold 0.50; Science similarity 0.95.
            </p>
          </div>
        </div>
      )}

      {/* VIEW 3: BASE VS LORA EVALUATION (SEPARATED CLEARLY) */}
      {viewMode === 'base_vs_lora' && replay && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
          <div className="rounded-2xl border border-slate-200 bg-white p-5 space-y-3 shadow-xs">
            <h3 className="text-base font-bold text-slate-900">Base Model vs LoRA v2 (480 Paired Held-Out Prompts)</h3>
            <div className="grid grid-cols-2 gap-3 font-mono text-xs">
              <div className="p-3 rounded-xl bg-slate-50 border border-slate-200">
                <div className="text-slate-500">Base Validator Pass</div>
                <div className="text-2xl font-bold text-slate-900 mt-1">93.125%</div>
                <div className="text-[11px] text-slate-500">Compliance 97.50% · Leak 4.58% · 1.690s</div>
              </div>
              <div className="p-3 rounded-xl bg-emerald-50 border border-emerald-200">
                <div className="text-emerald-800">LoRA v2 Validator Pass</div>
                <div className="text-2xl font-bold text-emerald-700 mt-1">95.833%</div>
                <div className="text-[11px] text-emerald-800">Compliance 99.17% · Leak 3.54% · 2.845s</div>
              </div>
            </div>
            <p className="text-xs text-slate-600">
              Cluster-bootstrap Δ = +2.708 pp (95% CI: +0.529 to +4.989 pp). Best LoRA checkpoint at step 250 (eval_loss 0.2023220).
            </p>
          </div>
          <div className="rounded-2xl border border-amber-300 bg-amber-50/70 p-5 space-y-3">
            <div className="flex items-center gap-2 font-bold text-sm text-amber-950">
              <AlertTriangle className="w-4 h-4 text-amber-600" />
              <span>Independent Challenge (Separate from Validator Pass Rate)</span>
            </div>
            <div className="text-xs text-slate-800 space-y-1.5">
              <div>Science (23 claims): Base <strong>11/23 (47.83%)</strong> · LoRA <strong>11/23 (47.83%)</strong> (zero improvement).</div>
              <div>Coding functional correctness (23 tasks): <strong className="font-mono bg-white px-2 py-0.5 rounded border border-amber-300">NOT MEASURED</strong> (never displayed as 0%).</div>
              <div>Answer-conditioned Level 4: Science 31/31 parsed labels · Coding 26/26 valid ASTs.</div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
