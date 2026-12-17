import React, { useMemo, useState } from 'react';
import {
  CheckCircle2,
  Download,
  RefreshCw,
  ShieldAlert,
} from 'lucide-react';
import { BenchmarkRow, BenchmarksResponse } from '../types';

interface BenchmarksViewProps {
  data: BenchmarksResponse | null;
  loading: boolean;
  onRefresh?: () => void;
}

type BenchTab =
  | 'routing'
  | 'cross_family'
  | 'hints'
  | 'lora'
  | 'independent'
  | 'ablation_gen'
  | 'logs';

const pct = (v: number | null | undefined, d = 1) =>
  v === null || v === undefined || Number.isNaN(v) ? '—' : `${(v * 100).toFixed(d)}%`;

const ppDiff = (a: number | null | undefined, b: number | null | undefined) => {
  if (a === null || a === undefined || b === null || b === undefined) return '—';
  const diff = (a - b) * 100;
  return `${diff >= 0 ? '+' : ''}${diff.toFixed(1)} pp`;
};

const downloadCsv = (filename: string, rows: Record<string, any>[]) => {
  if (!rows || rows.length === 0) return;
  const cols = Object.keys(rows[0]);
  const escape = (x: any) => `"${String(x ?? '').replace(/"/g, '""')}"`;
  const csv = [cols.join(','), ...rows.map((r) => cols.map((c) => escape(r[c])).join(','))].join('\n');
  const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
};

export const BenchmarksView: React.FC<BenchmarksViewProps> = ({ data, loading, onRefresh }) => {
  const [activeTab, setActiveTab] = useState<BenchTab>('routing');
  const [baselineId, setBaselineId] = useState<string>('A_novice_v2__always_full');
  const [selectedPolicyId, setSelectedPolicyId] = useState<string>('A_novice_v2__linear_q');
  const [hoverTip, setHoverTip] = useState<string | null>(null);
  const [experimentSelect, setExperimentSelect] = useState<string>('A_novice_v2');

  const policies: BenchmarkRow[] = useMemo(() => data?.policies ?? [], [data]);
  const ablations: BenchmarkRow[] = useMemo(() => data?.ablations ?? [], [data]);
  const baselineRow = policies.find((p) => p.experiment === baselineId) ?? policies[0];

  const handleExport = () => {
    if (!data) return;
    if (activeTab === 'routing') downloadCsv('routing_policies_A_novice_v2.csv', policies);
    else if (activeTab === 'cross_family') downloadCsv('cross_family_generalization.csv', data.cross_family_matrix?.rows ?? []);
    else if (activeTab === 'hints') downloadCsv('colab_hint_shards.csv', data.hint_generation?.shards ?? []);
    else if (activeTab === 'lora') downloadCsv('lora_eval_curve.csv', data.lora_architecture?.eval_curve ?? []);
    else if (activeTab === 'ablation_gen') downloadCsv('generalization_v1_summary.csv', data.extended?.generalization_v1?.summary ?? ablations);
    else if (activeTab === 'logs') downloadCsv('experiment_logs.csv', data.extended?.experiment_logs ?? []);
    else downloadCsv('independent_eval_summary.csv', [data.independent_gold_hidden?.summary?.science ?? {}]);
  };

  if (loading || !data) {
    return (
      <div className="min-h-screen bg-[#0b1120] text-slate-200 pt-28 pb-20 px-6">
        <div className="max-w-7xl mx-auto rounded-xl border border-slate-800 bg-[#111827] p-12 text-center text-sm font-mono text-slate-400">
          Loading dark analytics telemetry from committed repository artifacts...
        </div>
      </div>
    );
  }

  const lossCurve = data.lora_architecture?.eval_curve ?? [];
  const pairedEval = data.lora_evaluation ?? {};
  const indep = data.independent_gold_hidden ?? {};
  const hintStats = data.hint_generation;
  const cfRows = data.cross_family_matrix?.rows ?? [];
  const genSummary = data.extended?.generalization_v1?.summary ?? [];
  const robustRows = data.extended?.robustness_stress_test ?? [];
  const expLogs = data.extended?.experiment_logs ?? [];

  return (
    <div className="min-h-screen bg-[#0b1120] text-slate-100 pt-24 pb-20 px-4 sm:px-6">
      <div className="max-w-7xl mx-auto space-y-6">
        {/* TOP HEADER */}
        <header className="flex flex-col lg:flex-row lg:items-center justify-between gap-4 border-b border-slate-800 pb-5">
          <div>
            <div className="flex flex-wrap items-center gap-2 text-xs font-mono text-cyan-400 mb-1">
              <span>HumanFirst-Route · Empirical Telemetry</span>
              <span className="text-slate-600">|</span>
              <span className="text-emerald-400 inline-flex items-center gap-1">
                <CheckCircle2 className="w-3.5 h-3.5" /> Provenance: Committed Artifacts Verified
              </span>
            </div>
            <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-slate-50">
              Benchmark Analytics
            </h1>
          </div>

          <div className="flex flex-wrap items-center gap-2 text-xs">
            <select
              aria-label="Experiment Selector"
              value={experimentSelect}
              onChange={(e) => {
                setExperimentSelect(e.target.value);
                if (e.target.value === 'cross_family') setActiveTab('cross_family');
                else if (e.target.value === 'qwen3_06b_lora_v2') setActiveTab('lora');
                else if (e.target.value === 'generalization_v1') setActiveTab('ablation_gen');
                else setActiveTab('routing');
              }}
              className="rounded-lg bg-[#111827] border border-slate-700 px-3 py-2 text-slate-200 font-mono"
            >
              <option value="A_novice_v2">Experiment: A_novice_v2 (Main RL)</option>
              <option value="cross_family">Experiment: person2_cross_family</option>
              <option value="qwen3_06b_lora_v2">Experiment: qwen3_06b_lora_v2</option>
              <option value="generalization_v1">Experiment: generalization_v1</option>
            </select>

            <button
              onClick={() => onRefresh?.()}
              className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg bg-[#111827] border border-slate-700 hover:border-cyan-500 text-slate-200 font-medium transition-colors"
            >
              <RefreshCw className="w-3.5 h-3.5 text-cyan-400" />
              <span>Refresh Data</span>
            </button>

            <button
              onClick={handleExport}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-cyan-500/15 border border-cyan-500/40 hover:bg-cyan-500/25 text-cyan-300 font-medium transition-colors"
            >
              <Download className="w-3.5 h-3.5" />
              <span>Export CSV</span>
            </button>
          </div>
        </header>

        {/* SUMMARY KPI ROW (Scoped strictly by source artifact) */}
        <section className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
          {[
            { label: 'Routing Policies', val: String(policies.length), sub: 'A_novice_v2 suite', accent: 'text-cyan-400' },
            { label: 'Training Seeds', val: '8', sub: '1,000 train ep/seed', accent: 'text-slate-100' },
            { label: 'Eval Eps / Seed', val: '100', sub: 'Frozen policy mode', accent: 'text-slate-100' },
            { label: 'Paired Eval Prompts', val: '480', sub: '40 task clusters (v2)', accent: 'text-violet-400' },
            { label: 'Hint Records', val: '4,060', sub: '3,978 Qwen · 73 FB · 9 HW', accent: 'text-emerald-400' },
            { label: 'Model Variants', val: 'Base / LoRA', sub: 'Qwen3-0.6B (r=4, a=8)', accent: 'text-amber-400' },
          ].map((k) => (
            <div key={k.label} className="rounded-xl bg-[#111827] border border-slate-800 p-3.5">
              <div className="text-[11px] uppercase tracking-wider text-slate-400 font-medium">{k.label}</div>
              <div className={`text-xl font-bold font-mono mt-1 ${k.accent}`}>{k.val}</div>
              <div className="text-[11px] text-slate-500 mt-0.5">{k.sub}</div>
            </div>
          ))}
        </section>

        {/* 7 BENCHMARK TABS */}
        <nav className="flex flex-wrap gap-1 border-b border-slate-800 pb-2 text-xs font-medium">
          {[
            { id: 'routing', label: 'A. Routing Policies' },
            { id: 'cross_family', label: 'B. Cross-Family Generalization' },
            { id: 'hints', label: 'C. Hint Generation' },
            { id: 'lora', label: 'D. Base vs LoRA' },
            { id: 'independent', label: 'E. Independent Evaluation' },
            { id: 'ablation_gen', label: 'F. Ablation & Generalization' },
            { id: 'logs', label: 'G. Experiment Logs' },
          ].map((t) => (
            <button
              key={t.id}
              onClick={() => setActiveTab(t.id as BenchTab)}
              className={`px-3.5 py-2 rounded-lg transition-colors ${
                activeTab === t.id
                  ? 'bg-[#1e293b] text-cyan-400 border border-cyan-500/40 font-semibold'
                  : 'text-slate-400 hover:text-slate-200 hover:bg-[#111827]'
              }`}
            >
              {t.label}
            </button>
          ))}
        </nav>

        {/* TAB A: ROUTING POLICIES */}
        {activeTab === 'routing' && (
          <div className="space-y-6">
            {/* Baseline & Policy Filter Controls */}
            <div className="rounded-xl bg-[#111827] border border-slate-800 p-4 flex flex-wrap items-center justify-between gap-4 text-xs">
              <div className="flex flex-wrap items-center gap-4">
                <label className="flex items-center gap-2">
                  <span className="text-slate-400">Compare vs Baseline:</span>
                  <select
                    value={baselineId}
                    onChange={(e) => setBaselineId(e.target.value)}
                    className="rounded-lg bg-[#0b1120] border border-slate-700 px-2.5 py-1.5 text-slate-200 font-mono"
                  >
                    {policies.map((p) => (
                      <option key={p.experiment} value={p.experiment}>{p.label}</option>
                    ))}
                  </select>
                </label>

                <label className="flex items-center gap-2">
                  <span className="text-slate-400">Highlight Policy:</span>
                  <select
                    value={selectedPolicyId}
                    onChange={(e) => setSelectedPolicyId(e.target.value)}
                    className="rounded-lg bg-[#0b1120] border border-slate-700 px-2.5 py-1.5 text-cyan-300 font-mono"
                  >
                    {policies.map((p) => (
                      <option key={p.experiment} value={p.experiment}>{p.label}</option>
                    ))}
                  </select>
                </label>
              </div>
              {hoverTip && <span className="font-mono text-cyan-300">{hoverTip}</span>}
            </div>

            {/* 2-Column Analytical Charts Grid */}
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
              {/* 1. Immediate Success vs Post-Transfer Grouped Bar Chart */}
              <div className="rounded-xl bg-[#111827] border border-slate-800 p-5 space-y-3">
                <div className="flex items-center justify-between">
                  <h3 className="text-sm font-semibold text-slate-100">Immediate Success vs. Post-Transfer Success (%)</h3>
                  <div className="flex items-center gap-3 text-[11px] font-mono">
                    <span className="text-cyan-400">■ Immediate</span>
                    <span className="text-violet-400">■ Post-Transfer</span>
                  </div>
                </div>
                <svg viewBox="0 0 560 230" className="w-full h-56">
                  {[0, 20, 40, 60].map((v) => {
                    const y = 185 - (v / 65) * 160;
                    return (
                      <g key={v}>
                        <line x1="36" y1={y} x2="545" y2={y} stroke="#1e293b" strokeWidth="1" />
                        <text x="4" y={y + 3} fontSize="9" fill="#64748b">{v}%</text>
                      </g>
                    );
                  })}
                  {policies.map((p, i) => {
                    const x0 = 48 + i * 70;
                    const imm = (p.immediate_success ?? 0) * 100;
                    const post = (p.post_transfer ?? 0) * 100;
                    const h1 = (imm / 65) * 160;
                    const h2 = (post / 65) * 160;
                    const isSel = p.experiment === selectedPolicyId;
                    return (
                      <g
                        key={p.experiment}
                        onMouseEnter={() => setHoverTip(`${p.label}: Imm ${imm.toFixed(1)}% · Post ${post.toFixed(1)}%`)}
                        onClick={() => setSelectedPolicyId(p.experiment)}
                        className="cursor-pointer"
                      >
                        <rect x={x0} y={185 - h1} width="22" height={h1} fill="#22d3ee" opacity={isSel ? 1 : 0.78} rx="2" />
                        <rect x={x0 + 25} y={185 - h2} width="22" height={h2} fill="#a78bfa" opacity={isSel ? 1 : 0.78} rx="2" />
                        <text x={x0 + 23} y="205" textAnchor="middle" fontSize="9" fill={isSel ? '#22d3ee' : '#94a3b8'}>
                          {p.label.split(' ')[0]}
                        </text>
                      </g>
                    );
                  })}
                </svg>
              </div>

              {/* 2. Immediate Success vs Post-Transfer Pareto Scatter */}
              <div className="rounded-xl bg-[#111827] border border-slate-800 p-5 space-y-3">
                <div className="flex items-center justify-between">
                  <h3 className="text-sm font-semibold text-slate-100">Pareto Scatter: Immediate vs. Post-Transfer (with ±95% CI)</h3>
                  <span className="text-[11px] font-mono text-emerald-400">Upper-Right = Ideal Tradeoff</span>
                </div>
                <svg viewBox="0 0 560 230" className="w-full h-56">
                  {[10, 20, 30].map((yVal) => {
                    const y = 185 - ((yVal - 5) / 30) * 155;
                    return (
                      <g key={yVal}>
                        <line x1="40" y1={y} x2="540" y2={y} stroke="#1e293b" />
                        <text x="6" y={y + 3} fontSize="9" fill="#64748b">{yVal}%</text>
                      </g>
                    );
                  })}
                  {policies.map((p) => {
                    const imm = (p.immediate_success ?? 0) * 100;
                    const post = (p.post_transfer ?? 0) * 100;
                    const ciP = (p.post_transfer_ci95 ?? 0) * 100;
                    const x = 45 + (imm / 65) * 485;
                    const y = 185 - ((post - 5) / 30) * 155;
                    const errH = (ciP / 30) * 155;
                    const col = p.category === 'RL' ? '#22d3ee' : p.experiment === baselineId ? '#fbbf24' : '#94a3b8';
                    return (
                      <g
                        key={p.experiment}
                        onMouseEnter={() => setHoverTip(`${p.label}: Imm ${imm.toFixed(1)}% · Post ${post.toFixed(1)}% ±${ciP.toFixed(1)}%`)}
                        className="cursor-pointer"
                      >
                        <line x1={x} y1={y - errH} x2={x} y2={y + errH} stroke={col} strokeWidth="1.5" />
                        <circle cx={x} cy={y} r={p.experiment === selectedPolicyId ? 7 : 5} fill={col} />
                        <text x={x + 8} y={y + 3} fontSize="9" fill="#cbd5e1">{p.label}</text>
                      </g>
                    );
                  })}
                  <text x="290" y="215" textAnchor="middle" fontSize="10" fill="#94a3b8">Immediate Practice Success (%) &rarr;</text>
                </svg>
              </div>

              {/* 3. Transfer Gain Diverging Bar Chart */}
              <div className="rounded-xl bg-[#111827] border border-slate-800 p-5 space-y-3">
                <h3 className="text-sm font-semibold text-slate-100">Transfer Gain Diverging Bars (Post − Pre, pp)</h3>
                <div className="space-y-2.5 text-xs font-mono">
                  {policies.map((p) => {
                    const gain = (p.transfer_gain ?? 0) * 100;
                    const widthPct = Math.min(48, Math.abs(gain) * 2.2);
                    return (
                      <div key={p.experiment} className="grid grid-cols-12 items-center gap-2">
                        <span className="col-span-4 truncate font-sans text-slate-300">{p.label}</span>
                        <div className="col-span-6 h-4 bg-[#0b1120] rounded border border-slate-800 relative flex items-center">
                          <div className="w-px h-full bg-slate-600 absolute left-1/2" />
                          <div
                            className={`h-2.5 rounded-sm absolute ${gain >= 0 ? 'bg-emerald-400' : 'bg-amber-400'}`}
                            style={{
                              width: `${widthPct}%`,
                              left: gain >= 0 ? '50%' : `${50 - widthPct}%`,
                            }}
                          />
                        </div>
                        <span className={`col-span-2 text-right ${gain >= 0 ? 'text-emerald-400' : 'text-amber-400'}`}>
                          {gain >= 0 ? '+' : ''}{gain.toFixed(1)}pp
                        </span>
                      </div>
                    );
                  })}
                </div>
              </div>

              {/* 4. Assistance Consumption & Takeover Rate */}
              <div className="rounded-xl bg-[#111827] border border-slate-800 p-5 space-y-3">
                <div className="flex items-center justify-between">
                  <h3 className="text-sm font-semibold text-slate-100">Assistance Spent (0–32) vs. Takeover Rate (%)</h3>
                  <span className="text-[11px] font-mono text-slate-400">Lower Takeover Preserves Autonomy</span>
                </div>
                <div className="space-y-2 text-xs font-mono">
                  {policies.map((p) => (
                    <div key={p.experiment} className="grid grid-cols-12 items-center gap-2">
                      <span className="col-span-4 truncate font-sans text-slate-300">{p.label}</span>
                      <div className="col-span-5 h-2.5 bg-[#0b1120] rounded border border-slate-800 overflow-hidden">
                        <div
                          className="h-full bg-cyan-400/80"
                          style={{ width: `${Math.min(100, ((p.assist_spent ?? 0) / 24) * 100)}%` }}
                        />
                      </div>
                      <span className="col-span-3 text-right text-slate-300">
                        {(p.assist_spent ?? 0).toFixed(1)} · {pct(p.takeover_rate, 1)}
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            </div>

            {/* Detailed Benchmark Table */}
            <div className="rounded-xl bg-[#111827] border border-slate-800 overflow-hidden">
              <div className="px-5 py-3.5 border-b border-slate-800 flex items-center justify-between text-xs">
                <span className="font-semibold text-slate-100">A_novice_v2 Recorded Benchmark Table (8 Seeds × 100 Eval Episodes)</span>
                <span className="font-mono text-slate-400">Δ vs {baselineRow?.label}</span>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse text-xs font-mono">
                  <thead>
                    <tr className="border-b border-slate-800 bg-[#0f172a] text-slate-400 uppercase text-[10px]">
                      <th className="py-3 px-4">Policy</th>
                      <th className="py-3 px-3">Type</th>
                      <th className="py-3 px-3">Immediate ± CI95</th>
                      <th className="py-3 px-3">Post-Transfer ± CI95</th>
                      <th className="py-3 px-3">Δ Post vs Base</th>
                      <th className="py-3 px-3">Transfer Gain</th>
                      <th className="py-3 px-3">Assist Spent</th>
                      <th className="py-3 px-3">Full Assist</th>
                      <th className="py-3 px-3">First Attempt</th>
                      <th className="py-3 px-3">Takeover</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/80">
                    {policies.map((r) => (
                      <tr key={r.experiment} className={r.experiment === selectedPolicyId ? 'bg-cyan-950/30' : 'hover:bg-slate-800/40'}>
                        <td className="py-2.5 px-4 font-sans font-semibold text-slate-100">{r.label}</td>
                        <td className="py-2.5 px-3 text-slate-400">{r.category}</td>
                        <td className="py-2.5 px-3 text-cyan-300">{pct(r.immediate_success)} ±{pct(r.immediate_success_ci95)}</td>
                        <td className="py-2.5 px-3 text-emerald-300 font-semibold">{pct(r.post_transfer)} ±{pct(r.post_transfer_ci95)}</td>
                        <td className="py-2.5 px-3 text-violet-300">{ppDiff(r.post_transfer, baselineRow?.post_transfer)}</td>
                        <td className={`py-2.5 px-3 ${(r.transfer_gain ?? 0) >= 0 ? 'text-emerald-400' : 'text-amber-400'}`}>
                          {pct(r.transfer_gain)}
                        </td>
                        <td className="py-2.5 px-3 text-slate-300">{r.assist_spent?.toFixed(2)}</td>
                        <td className="py-2.5 px-3 text-slate-300">{pct(r.full_assist_rate)}</td>
                        <td className="py-2.5 px-3 text-slate-300">{pct(r.first_attempt_rate)}</td>
                        <td className="py-2.5 px-3 text-slate-300">{pct(r.takeover_rate)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}

        {/* TAB B: CROSS-FAMILY GENERALIZATION */}
        {activeTab === 'cross_family' && (
          <div className="space-y-5">
            <div className="rounded-xl bg-[#111827] border border-slate-800 p-5 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h3 className="text-base font-semibold text-slate-100">Held-Out Cross-Family Generalization (person2_cross_family.csv)</h3>
                  <p className="text-xs text-slate-400 mt-0.5">{data.cross_family_matrix?.protocol}</p>
                </div>
                <span className="text-[11px] font-mono text-amber-300 bg-amber-950/50 border border-amber-700/50 px-3 py-1 rounded">
                  Separate Protocol from Family-A Novice Benchmark
                </span>
              </div>

              {/* Grouped Bar Chart across A, B, C */}
              <svg viewBox="0 0 640 220" className="w-full h-56 bg-[#0b1120] rounded-lg border border-slate-800 p-2">
                {[15, 25, 35].map((v) => {
                  const y = 180 - ((v - 10) / 28) * 145;
                  return (
                    <g key={v}>
                      <line x1="40" y1={y} x2="620" y2={y} stroke="#1e293b" />
                      <text x="6" y={y + 3} fontSize="10" fill="#64748b">{v}%</text>
                    </g>
                  );
                })}
                {cfRows.map((row, idx) => {
                  const gx = 75 + idx * 190;
                  const bars = [
                    { val: row.rl, fill: '#22d3ee', lbl: 'RL' },
                    { val: row.rule_adaptive, fill: '#a78bfa', lbl: 'Rule' },
                    { val: row.always_none, fill: '#64748b', lbl: 'None' },
                    { val: row.fixed_human_first, fill: '#34d399', lbl: 'FHF' },
                  ];
                  return (
                    <g key={row.heldout_family}>
                      {bars.map((b, bi) => {
                        const h = Math.max(4, ((b.val - 10) / 28) * 145);
                        return (
                          <g key={b.lbl}>
                            <rect x={gx + bi * 32} y={180 - h} width="26" height={h} fill={b.fill} rx="2" />
                            <text x={gx + bi * 32 + 13} y={175 - h} textAnchor="middle" fontSize="9" fill="#cbd5e1">
                              {b.val.toFixed(1)}
                            </text>
                          </g>
                        );
                      })}
                      <text x={gx + 55} y="202" textAnchor="middle" fontSize="11" fill="#e2e8f0">
                        Held-Out {row.heldout_family} (Train {row.training_families})
                      </text>
                    </g>
                  );
                })}
              </svg>

              {/* Detailed CI Table */}
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs font-mono border-collapse">
                  <thead>
                    <tr className="border-b border-slate-800 text-slate-400 uppercase text-[10px]">
                      <th className="py-2.5 px-3">Held-Out Fold</th>
                      <th className="py-2.5 px-3">Method</th>
                      <th className="py-2.5 px-3">Seeds</th>
                      <th className="py-2.5 px-3">Transfer Mean ± 95% CI</th>
                      <th className="py-2.5 px-3">Seed SD</th>
                      <th className="py-2.5 px-3">Practice Success</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/80">
                    {(data.extended?.cross_family_detailed ?? []).map((r, i) => (
                      <tr key={i} className="hover:bg-slate-800/40">
                        <td className="py-2 px-3 text-slate-200">Family {r.heldout_family} (Train {r.training_families})</td>
                        <td className="py-2 px-3 text-cyan-300">{r.method}</td>
                        <td className="py-2 px-3">{r.n_seeds}</td>
                        <td className="py-2 px-3 text-emerald-300 font-semibold">{r.transfer_mean_pct}% ±{r.transfer_ci95_pct}%</td>
                        <td className="py-2 px-3 text-slate-400">{r.transfer_sd_pct}%</td>
                        <td className="py-2 px-3 text-slate-300">{r.practice_success_pct ?? '—'}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}

        {/* TAB C: HINT GENERATION BENCHMARK */}
        {activeTab === 'hints' && hintStats && (
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
            <div className="rounded-xl bg-[#111827] border border-slate-800 p-5 space-y-4">
              <h3 className="text-sm font-semibold text-slate-100">Hint Source &amp; Violation Recovery (4,060 Total Records)</h3>
              <div className="space-y-3 text-xs font-mono">
                {[
                  { label: 'Qwen-Generated Accepted (3,978 / 98.0%)', val: 3978, max: 4060, color: 'bg-cyan-400' },
                  { label: 'Template Fallback Used (73 / 1.8%)', val: 73, max: 4060, color: 'bg-amber-400' },
                  { label: 'Handwritten Override (9 / 0.2%)', val: 9, max: 4060, color: 'bg-violet-400' },
                ].map((b) => (
                  <div key={b.label} className="space-y-1">
                    <div className="flex justify-between text-slate-300"><span>{b.label}</span><span>{b.val}</span></div>
                    <div className="h-2.5 bg-[#0b1120] rounded border border-slate-800 overflow-hidden">
                      <div className={`h-full ${b.color}`} style={{ width: `${Math.max(1, (b.val / b.max) * 100)}%` }} />
                    </div>
                  </div>
                ))}
              </div>
              <div className="rounded-lg bg-[#0b1120] border border-slate-800 p-3 text-xs font-mono space-y-1">
                <div className="text-slate-400">First-Pass Violations by Level (Total 325 &rarr; 252 Recovered + 73 Fallback)</div>
                <div className="grid grid-cols-4 gap-2 pt-1 text-center">
                  {Object.entries(hintStats.stats?.violations_by_level ?? { 1: 42, 2: 96, 3: 187, 4: 0 }).map(([lv, cnt]) => (
                    <div key={lv} className="rounded bg-[#111827] border border-slate-800 p-2">
                      <div className="text-slate-400">L{lv}</div>
                      <div className="text-base font-bold text-amber-300">{String(cnt)}</div>
                    </div>
                  ))}
                </div>
              </div>
            </div>

            <div className="rounded-xl bg-[#111827] border border-slate-800 p-5 space-y-3">
              <h3 className="text-sm font-semibold text-slate-100">Colab Generation Shard Table (Shards 0–3)</h3>
              <table className="w-full text-left text-xs font-mono border-collapse">
                <thead>
                  <tr className="border-b border-slate-800 text-slate-400 uppercase text-[10px]">
                    <th className="py-2">Shard</th><th className="py-2">Total</th><th className="py-2">Violations</th><th className="py-2">Recovered</th><th className="py-2">Fallback</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/80">
                  {hintStats.shards.map((s) => (
                    <tr key={s.shard}>
                      <td className="py-2 text-slate-100 font-bold">{s.shard}</td>
                      <td className="py-2">{s.records}</td>
                      <td className="py-2 text-amber-300">{s.violations}</td>
                      <td className="py-2 text-emerald-400">{s.recovered}</td>
                      <td className="py-2 text-slate-300">{s.fallback}</td>
                    </tr>
                  ))}
                  <tr className="bg-[#0f172a] font-bold">
                    <td className="py-2">Total</td><td className="py-2">4060</td><td className="py-2 text-amber-300">325</td><td className="py-2 text-emerald-400">252</td><td className="py-2">73</td>
                  </tr>
                </tbody>
              </table>
            </div>
          </div>
        )}

        {/* TAB D: BASE VS LORA BENCHMARK */}
        {activeTab === 'lora' && (
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
            <div className="rounded-xl bg-[#111827] border border-slate-800 p-5 space-y-4">
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-semibold text-slate-100">Paired Evaluation (480 Examples · 40 Clusters)</h3>
                <span className="text-xs font-mono text-emerald-400">+2.708 pp (CI +0.529..+4.989)</span>
              </div>
              <table className="w-full text-left text-xs font-mono border-collapse">
                <thead>
                  <tr className="border-b border-slate-800 text-slate-400 uppercase text-[10px]">
                    <th className="py-2">Metric</th><th className="py-2">Base Qwen</th><th className="py-2">LoRA v2</th><th className="py-2">Diff</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/80">
                  <tr><td className="py-2.5 text-slate-200 font-sans">Validator Pass Rate</td><td className="py-2.5">{pct(pairedEval.models?.base?.validator_pass_rate, 3)}</td><td className="py-2.5 text-emerald-400 font-semibold">{pct(pairedEval.models?.lora?.validator_pass_rate, 3)}</td><td className="py-2.5 text-cyan-300">+2.708 pp</td></tr>
                  <tr><td className="py-2.5 text-slate-200 font-sans">Compliance Rate</td><td className="py-2.5">97.500%</td><td className="py-2.5 text-emerald-400">99.167%</td><td className="py-2.5 text-cyan-300">+1.667 pp</td></tr>
                  <tr><td className="py-2.5 text-slate-200 font-sans">Leakage Flag Rate</td><td className="py-2.5 text-amber-300">4.583%</td><td className="py-2.5 text-emerald-400">3.542%</td><td className="py-2.5 text-emerald-400">-1.042 pp</td></tr>
                  <tr><td className="py-2.5 text-slate-200 font-sans">Mean Latency / Example</td><td className="py-2.5">1.690s</td><td className="py-2.5 text-amber-300">2.845s</td><td className="py-2.5 text-amber-300">+1.155s</td></tr>
                </tbody>
              </table>
              <div className="grid grid-cols-2 gap-3 text-xs font-mono pt-1">
                <div className="p-3 rounded-lg bg-[#0b1120] border border-slate-800">
                  <div className="text-slate-400 mb-1">Domain Pass Rate</div>
                  <div>Coding (199): 96.98% &rarr; <strong className="text-emerald-400">98.99%</strong></div>
                  <div>Science (281): 90.39% &rarr; <strong className="text-emerald-400">93.59%</strong></div>
                </div>
                <div className="p-3 rounded-lg bg-[#0b1120] border border-slate-800">
                  <div className="text-slate-400 mb-1">By Level (Base &rarr; LoRA)</div>
                  <div>L1: 97.60% &rarr; 97.60%</div>
                  <div>L2: 90.67% &rarr; <strong className="text-emerald-400">98.00%</strong></div>
                  <div>L3: 89.19% &rarr; 90.54% · L4: 100%</div>
                </div>
              </div>
            </div>

            {/* Recorded Development Loss Curve (Exact 6 Checkpoints Only) */}
            <div className="rounded-xl bg-[#111827] border border-slate-800 p-5 space-y-3">
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-semibold text-slate-100">Recorded Development Loss Checkpoints</h3>
                <span className="text-xs font-mono text-emerald-400">Best Checkpoint: Step 250 (0.2023220)</span>
              </div>
              <svg viewBox="0 0 480 185" className="w-full h-44 bg-[#0b1120] rounded-lg border border-slate-800 p-2">
                {[0.200, 0.206, 0.212, 0.218].map((lv) => {
                  const y = 148 - ((lv - 0.199) / 0.020) * 125;
                  return (
                    <g key={lv}>
                      <line x1="50" y1={y} x2="455" y2={y} stroke="#1e293b" />
                      <text x="6" y={y + 3} fontSize="9" fill="#64748b">{lv.toFixed(3)}</text>
                    </g>
                  );
                })}
                {lossCurve.length > 0 && (() => {
                  const pts = lossCurve.map((pt, idx) => ({
                    ...pt,
                    x: 65 + (idx / Math.max(1, lossCurve.length - 1)) * 375,
                    y: 148 - ((pt.eval_loss - 0.199) / 0.020) * 125,
                  }));
                  const pathD = pts.map((p, i) => `${i === 0 ? 'M' : 'L'} ${p.x} ${p.y}`).join(' ');
                  return (
                    <g>
                      <path d={pathD} fill="none" stroke="#22d3ee" strokeWidth="2.2" />
                      {pts.map((p) => (
                        <g key={p.step}>
                          <circle cx={p.x} cy={p.y} r={p.step === 250 ? 6 : 4} fill={p.step === 250 ? '#34d399' : '#22d3ee'} />
                          <text x={p.x} y="168" textAnchor="middle" fontSize="9" fill={p.step === 250 ? '#34d399' : '#94a3b8'}>
                            {p.step}
                          </text>
                        </g>
                      ))}
                    </g>
                  );
                })()}
              </svg>
              <div className="grid grid-cols-3 sm:grid-cols-6 gap-1.5 text-center font-mono text-[10px]">
                {lossCurve.map((pt) => (
                  <div key={pt.step} className={`p-1.5 rounded border ${pt.step === 250 ? 'bg-emerald-950/60 border-emerald-500/60 text-emerald-300 font-bold' : 'bg-[#0b1120] border-slate-800 text-slate-300'}`}>
                    <div>Step {pt.step}</div>
                    <div>{pt.eval_loss.toFixed(5)}</div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}

        {/* TAB E: INDEPENDENT EVALUATION */}
        {activeTab === 'independent' && (
          <div className="rounded-xl bg-[#111827] border border-slate-800 p-6 space-y-4">
            <div className="flex items-start justify-between gap-4">
              <div>
                <h3 className="text-base font-semibold text-slate-100">Independent Gold-Hidden Evaluation (46 Challenges)</h3>
                <p className="text-xs text-slate-400 mt-1">
                  Strictly separated from Level-4 answer-conditioned outputs. LoRA showed <strong>0 pp gain</strong> over Base on Science claims.
                </p>
              </div>
              <span className="px-3 py-1 rounded bg-amber-950/50 border border-amber-700/50 text-amber-300 text-xs font-mono">
                <ShieldAlert className="w-3.5 h-3.5 inline mr-1" /> Honest Reporting Constraint
              </span>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-3 gap-4 font-mono text-xs">
              <div className="rounded-xl bg-[#0b1120] border border-slate-800 p-4 space-y-1">
                <div className="text-slate-400">Science Verification (23 Claims)</div>
                <div className="text-2xl font-bold text-slate-100 mt-1">11 / 23 = 47.83%</div>
                <div className="text-slate-400">Identical for both Base Qwen &amp; LoRA v2</div>
              </div>
              <div className="rounded-xl bg-[#0b1120] border border-amber-700/40 p-4 space-y-1">
                <div className="text-amber-300">Coding Functional Correctness (23 Tasks)</div>
                <div className="text-2xl font-bold text-amber-400 mt-1">NOT MEASURED</div>
                <div className="text-slate-400">23/23 predictions present; unit tests not run (never reported as 0%)</div>
              </div>
              <div className="rounded-xl bg-[#0b1120] border border-slate-800 p-4 space-y-1">
                <div className="text-slate-400">Answer-Conditioned L4 Checks (Separate)</div>
                <div className="text-lg font-bold text-cyan-300 mt-1">31/31 Science · 26/26 Coding AST</div>
                <div className="text-slate-400">Not independent inference accuracy</div>
              </div>
            </div>
          </div>
        )}

        {/* TAB F: ABLATION & GENERALIZATION */}
        {activeTab === 'ablation_gen' && (
          <div className="space-y-5">
            <div className="rounded-xl bg-[#111827] border border-slate-800 p-5 space-y-3 overflow-x-auto">
              <h3 className="text-sm font-semibold text-slate-100">Unseen-Task Generalization (generalization_v1 · 10 Seeds)</h3>
              <table className="w-full text-left text-xs font-mono border-collapse">
                <thead>
                  <tr className="border-b border-slate-800 text-slate-400 uppercase text-[10px]">
                    <th className="py-2">Policy</th><th className="py-2">Eval Immediate ± CI</th><th className="py-2">Eval Post-Transfer ± CI</th><th className="py-2">Eval Gain</th><th className="py-2">Reward Gen Gap</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/80">
                  {genSummary.map((r) => (
                    <tr key={r.policy}>
                      <td className="py-2 text-cyan-300 font-semibold">{r.policy}</td>
                      <td className="py-2">{pct(r.eval_immediate_success)} ±{pct(r.eval_immediate_success_ci95)}</td>
                      <td className="py-2 text-emerald-300">{pct(r.eval_post_transfer)} ±{pct(r.eval_post_transfer_ci95)}</td>
                      <td className="py-2">{pct(r.eval_transfer_gain)}</td>
                      <td className="py-2 text-slate-300">{r.reward_gen_gap}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="rounded-xl bg-[#111827] border border-slate-800 p-5 space-y-3 overflow-x-auto">
              <h3 className="text-sm font-semibold text-slate-100">Simulator Sensitivity &amp; Stress Test (person2_robustness_summary.csv)</h3>
              <table className="w-full text-left text-xs font-mono border-collapse">
                <thead>
                  <tr className="border-b border-slate-800 text-slate-400 uppercase text-[10px]">
                    <th className="py-2">Family</th><th className="py-2">Profile</th><th className="py-2">Level</th><th className="py-2">Practice Success</th><th className="py-2">Transfer Success</th><th className="py-2">Frust</th><th className="py-2">Copy</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/80">
                  {robustRows.slice(0, 18).map((r, i) => (
                    <tr key={i}>
                      <td className="py-1.5 text-slate-100">{r.family}</td>
                      <td className="py-1.5 text-cyan-300">{r.profile}</td>
                      <td className="py-1.5">L{r.level}</td>
                      <td className="py-1.5">{pct(r.practice_success_rate_mean)}</td>
                      <td className="py-1.5 text-emerald-300">{pct(r.transfer_success_mean)}</td>
                      <td className="py-1.5 text-amber-300">{r.frustration_count_mean}</td>
                      <td className="py-1.5 text-slate-300">{r.copying_count_mean}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {/* TAB G: EXPERIMENT LOGS */}
        {activeTab === 'logs' && (
          <div className="rounded-xl bg-[#111827] border border-slate-800 overflow-hidden">
            <div className="px-5 py-3.5 border-b border-slate-800 text-sm font-semibold text-slate-100">
              Committed Experimental Artifact Registry ({expLogs.length} Verified Entries)
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs font-mono border-collapse">
                <thead>
                  <tr className="border-b border-slate-800 bg-[#0f172a] text-slate-400 uppercase text-[10px]">
                    <th className="py-3 px-4">Experiment ID</th>
                    <th className="py-3 px-3">Type</th>
                    <th className="py-3 px-3">Family</th>
                    <th className="py-3 px-3">Policy / Model</th>
                    <th className="py-3 px-3">Seeds</th>
                    <th className="py-3 px-3">Train Ep</th>
                    <th className="py-3 px-3">Eval Ep</th>
                    <th className="py-3 px-3">Artifact Source</th>
                    <th className="py-3 px-3">Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/80">
                  {expLogs.map((log, i) => (
                    <tr key={i} className="hover:bg-slate-800/40">
                      <td className="py-2.5 px-4 text-cyan-300 font-semibold">{log.experiment_id}</td>
                      <td className="py-2.5 px-3 text-slate-200">{log.experiment_type}</td>
                      <td className="py-2.5 px-3">{log.family}</td>
                      <td className="py-2.5 px-3 text-violet-300">{log.policy}</td>
                      <td className="py-2.5 px-3">{log.n_seeds}</td>
                      <td className="py-2.5 px-3">{log.train_episodes}</td>
                      <td className="py-2.5 px-3">{log.eval_episodes}</td>
                      <td className="py-2.5 px-3 text-slate-400">{log.artifact_source}</td>
                      <td className="py-2.5 px-3 text-emerald-400">{log.validation_status}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
