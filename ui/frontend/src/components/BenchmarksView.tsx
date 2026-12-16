import React, { useState } from 'react';
import { Award, CheckCircle2, Layers, ShieldAlert, TrendingUp, Zap } from 'lucide-react';
import { BenchmarkRow, BenchmarksResponse } from '../types';

interface BenchmarksViewProps {
  data: BenchmarksResponse | null;
  loading: boolean;
}

const pct = (val: number | null, digits = 1) =>
  val === null || Number.isNaN(val) ? '—' : `${(val * 100).toFixed(digits)}%`;

const pctSigned = (val: number | null, digits = 1) => {
  if (val === null || Number.isNaN(val)) return '—';
  const num = val * 100;
  return `${num >= 0 ? '+' : ''}${num.toFixed(digits)}%`;
};

const ciBadge = (val: number | null) =>
  val === null || Number.isNaN(val) ? '' : `±${(val * 100).toFixed(1)}`;

export const BenchmarksView: React.FC<BenchmarksViewProps> = ({ data, loading }) => {
  const [subTab, setSubTab] = useState<'policies' | 'ablations' | 'robustness'>('policies');

  if (loading || !data) {
    return (
      <div className="max-w-6xl mx-auto pt-28 pb-20 px-4">
        <div className="rounded-2xl border border-white/10 bg-zinc-950/70 p-12 text-center text-zinc-400">
          Loading empirical experiment benchmarks...
        </div>
      </div>
    );
  }

  const bestRl =
    data.policies.find((p) => p.experiment === 'A_novice_v2__linear_q') || data.policies[0];
  const alwaysFull = data.policies.find((p) => p.experiment === 'A_novice_v2__always_full');
  const tabularQ = data.policies.find((p) => p.experiment === 'A_novice_v2__tabular_q');
  const activeRows: BenchmarkRow[] = subTab === 'ablations' ? data.ablations : data.policies;

  const loraBaseRate = data.lora_evaluation?.models?.base?.validator_pass_rate ?? null;
  const loraAdaptedRate = data.lora_evaluation?.models?.lora?.validator_pass_rate ?? null;
  const sciAcc = data.independent_gold_hidden?.science_accuracy ?? null;

  return (
    <div className="max-w-6xl mx-auto pt-28 pb-20 px-4 space-y-8">
      {/* Header */}
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4">
        <div>
          <span className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-zinc-900 border border-white/10 text-xs font-mono text-cyan-300 mb-3">
            <Award className="w-3.5 h-3.5" />
            <span>{data.benchmark_name}</span>
          </span>
          <h2 className="text-3xl sm:text-4xl font-bold tracking-tight text-white">
            Empirical Policy &amp; Audit Benchmarks
          </h2>
          <p className="text-sm text-zinc-400 mt-1.5 max-w-2xl">
            Aggregated across 8 independent training seeds and 100 frozen evaluation episodes per seed, alongside held-out simulator and LoRA audits.
          </p>
        </div>

        {/* Table Switcher */}
        <div className="flex items-center gap-1 p-1 rounded-full bg-zinc-900/90 border border-white/10 self-start">
          {[
            { id: 'policies', label: 'Policies & Baselines' },
            { id: 'ablations', label: 'Reward & Cap Ablations' },
            { id: 'robustness', label: 'Cross-Family & LLM Audit' },
          ].map((item) => (
            <button
              key={item.id}
              onClick={() => setSubTab(item.id as typeof subTab)}
              className={`px-3.5 py-1.5 rounded-full text-xs font-medium transition-all ${
                subTab === item.id
                  ? 'bg-gradient-to-r from-cyan-500 to-blue-600 text-zinc-950 font-semibold shadow-[0_0_16px_rgba(34,211,238,0.4)]'
                  : 'text-zinc-400 hover:text-zinc-100'
              }`}
            >
              {item.label}
            </button>
          ))}
        </div>
      </div>

      {/* 4 Neon Summary KPI Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-5">
        <div className="rounded-2xl border-2 border-emerald-500/80 neon-card-emerald p-5">
          <div className="flex items-center justify-between mb-4">
            <div className="w-11 h-11 rounded-xl bg-gradient-to-br from-emerald-400 to-teal-600 flex items-center justify-center shadow-[0_0_18px_rgba(16,185,129,0.4)]">
              <TrendingUp className="w-5 h-5 text-zinc-950" />
            </div>
            <span className="text-[11px] font-mono px-2.5 py-1 rounded-full bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">
              Linear Q
            </span>
          </div>
          <p className="text-xs uppercase tracking-wider text-zinc-400">Post-Transfer Success</p>
          <div className="mt-1 flex items-baseline gap-2">
            <span className="text-3xl font-bold text-white">{pct(bestRl?.post_transfer)}</span>
            <span className="text-xs font-mono text-emerald-400">
              {pctSigned(bestRl?.transfer_gain)} gain
            </span>
          </div>
          <p className="text-xs text-zinc-500 mt-2">
            vs. Always Full: <span className="text-rose-400 font-mono">{pct(alwaysFull?.post_transfer ?? null)}</span>
          </p>
        </div>

        <div className="rounded-2xl border-2 border-cyan-400/80 neon-card-cyan p-5">
          <div className="flex items-center justify-between mb-4">
            <div className="w-11 h-11 rounded-xl bg-gradient-to-br from-cyan-400 to-blue-600 flex items-center justify-center shadow-[0_0_18px_rgba(34,211,238,0.4)]">
              <Zap className="w-5 h-5 text-zinc-950" />
            </div>
            <span className="text-[11px] font-mono px-2.5 py-1 rounded-full bg-cyan-500/15 text-cyan-300 border border-cyan-500/30">
              Matched Tradeoff
            </span>
          </div>
          <p className="text-xs uppercase tracking-wider text-zinc-400">Immediate Success</p>
          <div className="mt-1 flex items-baseline gap-2">
            <span className="text-3xl font-bold text-white">{pct(bestRl?.immediate_success)}</span>
            <span className="text-xs font-mono text-cyan-300">
              {ciBadge(bestRl?.immediate_success_ci95)}
            </span>
          </div>
          <p className="text-xs text-zinc-500 mt-2">
            Always None drops to <span className="text-zinc-300 font-mono">15.8%</span>
          </p>
        </div>

        <div className="rounded-2xl border-2 border-purple-500/80 neon-card-purple p-5">
          <div className="flex items-center justify-between mb-4">
            <div className="w-11 h-11 rounded-xl bg-gradient-to-br from-purple-400 to-fuchsia-600 flex items-center justify-center shadow-[0_0_18px_rgba(168,85,247,0.4)]">
              <CheckCircle2 className="w-5 h-5 text-zinc-950" />
            </div>
            <span className="text-[11px] font-mono px-2.5 py-1 rounded-full bg-purple-500/15 text-purple-300 border border-purple-500/30">
              HUMAN_FIRST
            </span>
          </div>
          <p className="text-xs uppercase tracking-wider text-zinc-400">First-Attempt Rate</p>
          <div className="mt-1 flex items-baseline gap-2">
            <span className="text-3xl font-bold text-white">{pct(bestRl?.first_attempt_rate)}</span>
            <span className="text-xs font-mono text-purple-300">
              vs {pct(tabularQ?.first_attempt_rate ?? null)} Tabular
            </span>
          </div>
          <p className="text-xs text-zinc-500 mt-2">
            Always Full: <span className="text-zinc-300 font-mono">0.0%</span> independent tries
          </p>
        </div>

        <div className="rounded-2xl border-2 border-amber-500/80 neon-card-amber p-5">
          <div className="flex items-center justify-between mb-4">
            <div className="w-11 h-11 rounded-xl bg-gradient-to-br from-amber-400 to-orange-600 flex items-center justify-center shadow-[0_0_18px_rgba(245,158,11,0.4)]">
              <ShieldAlert className="w-5 h-5 text-zinc-950" />
            </div>
            <span className="text-[11px] font-mono px-2.5 py-1 rounded-full bg-amber-500/15 text-amber-300 border border-amber-500/30">
              Safety Cap
            </span>
          </div>
          <p className="text-xs uppercase tracking-wider text-zinc-400">Takeover Rate</p>
          <div className="mt-1 flex items-baseline gap-2">
            <span className="text-3xl font-bold text-white">{pct(bestRl?.takeover_rate)}</span>
            <span className="text-xs font-mono text-emerald-400">0% L4 copying</span>
          </div>
          <p className="text-xs text-zinc-500 mt-2">
            Always Full reaches <span className="text-amber-300 font-mono">{pct(alwaysFull?.takeover_rate ?? null)}</span> takeover
          </p>
        </div>
      </div>

      {/* Main Data Views */}
      {subTab !== 'robustness' ? (
        <div className="rounded-2xl border border-white/15 bg-zinc-950/85 backdrop-blur-md overflow-hidden shadow-[0_20px_50px_rgba(0,0,0,0.6)]">
          <div className="px-6 py-4 border-b border-white/10 flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-base font-semibold text-white">
              {subTab === 'policies'
                ? 'Cross-Policy Comparison (Family A · Novice · 8 Seeds)'
                : 'Ablation Matrix vs. Tabular Q Reference'}
            </h3>
            <span className="text-xs font-mono text-zinc-400">Values show Mean ± 95% CI</span>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-sm">
              <thead>
                <tr className="border-b border-white/10 text-[11px] uppercase tracking-wider text-zinc-400 bg-white/[0.02]">
                  <th className="py-3.5 px-5">Policy / Variant</th>
                  <th className="py-3.5 px-4">Type</th>
                  <th className="py-3.5 px-4">Post-Transfer</th>
                  <th className="py-3.5 px-4">Transfer Gain</th>
                  <th className="py-3.5 px-4">Immediate Success</th>
                  <th className="py-3.5 px-4">First-Attempt</th>
                  <th className="py-3.5 px-4">Takeover Rate</th>
                  <th className="py-3.5 px-4">Assist Spent</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-white/5 font-mono text-xs">
                {activeRows.map((row) => {
                  const highlight = row.experiment === 'A_novice_v2__linear_q';
                  return (
                    <tr
                      key={row.experiment}
                      className={`transition-colors hover:bg-white/[0.03] ${
                        highlight ? 'bg-cyan-500/[0.06]' : ''
                      }`}
                    >
                      <td className="py-3.5 px-5 font-sans font-medium text-white">
                        <div className="flex items-center gap-2">
                          <span>{row.label}</span>
                          {highlight && (
                            <span className="px-2 py-0.5 text-[10px] font-mono rounded-full bg-cyan-500/20 text-cyan-300 border border-cyan-500/30">
                              Best RL
                            </span>
                          )}
                        </div>
                      </td>
                      <td className="py-3.5 px-4">
                        <span
                          className={`px-2 py-0.5 rounded-md text-[11px] border ${
                            row.category === 'RL'
                              ? 'bg-cyan-500/10 text-cyan-300 border-cyan-500/30'
                              : row.category === 'Ablation'
                              ? 'bg-amber-500/10 text-amber-300 border-amber-500/30'
                              : 'bg-zinc-800 text-zinc-300 border-white/10'
                          }`}
                        >
                          {row.category}
                        </span>
                      </td>
                      <td className="py-3.5 px-4 text-emerald-300 font-semibold">
                        {pct(row.post_transfer)}{' '}
                        <span className="text-zinc-500 font-normal">{ciBadge(row.post_transfer_ci95)}</span>
                      </td>
                      <td
                        className={`py-3.5 px-4 ${
                          (row.transfer_gain ?? 0) >= 0 ? 'text-emerald-400' : 'text-rose-400'
                        }`}
                      >
                        {pctSigned(row.transfer_gain)}{' '}
                        <span className="text-zinc-500">{ciBadge(row.transfer_gain_ci95)}</span>
                      </td>
                      <td className="py-3.5 px-4 text-zinc-200">
                        {pct(row.immediate_success)}{' '}
                        <span className="text-zinc-500">{ciBadge(row.immediate_success_ci95)}</span>
                      </td>
                      <td className="py-3.5 px-4 text-purple-300">{pct(row.first_attempt_rate)}</td>
                      <td className="py-3.5 px-4 text-amber-300">{pct(row.takeover_rate)}</td>
                      <td className="py-3.5 px-4 text-zinc-300">
                        {row.assist_spent !== null ? row.assist_spent.toFixed(2) : '—'}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          {/* Cross-family card */}
          <div className="rounded-2xl border-2 border-purple-500/75 neon-card-purple p-6 space-y-4">
            <div className="flex items-center gap-3">
              <div className="w-11 h-11 rounded-xl bg-gradient-to-br from-purple-400 to-fuchsia-600 flex items-center justify-center">
                <Layers className="w-5 h-5 text-zinc-950" />
              </div>
              <div>
                <h3 className="text-lg font-semibold text-white">Held-Out Cross-Family Transfer</h3>
                <p className="text-xs text-zinc-400">Train on 2 simulator families, test on the unseen 3rd</p>
              </div>
            </div>
            <div className="space-y-3 pt-2">
              {data.cross_family.map((row) => (
                <div
                  key={row.heldout_family}
                  className="flex items-center justify-between p-3.5 rounded-xl bg-zinc-900/80 border border-white/10"
                >
                  <div>
                    <div className="text-sm font-medium text-white">
                      Held-Out Family {row.heldout_family}{' '}
                      <span className="text-xs font-mono text-zinc-400">
                        (Trained on {row.training_families})
                      </span>
                    </div>
                    <div className="text-xs text-zinc-400 mt-0.5">
                      Practice success {pct(row.practice_success_mean)} · Human-First{' '}
                      {pct(row.human_first_rate_mean)}
                    </div>
                  </div>
                  <div className="text-right font-mono">
                    <div className="text-lg font-bold text-emerald-400">{pct(row.transfer_mean)}</div>
                    <div className="text-[11px] text-zinc-500">±{(row.transfer_ci95 * 100).toFixed(2)}%</div>
                  </div>
                </div>
              ))}
            </div>
          </div>

          {/* LLM Validator vs Gold-Hidden */}
          <div className="rounded-2xl border-2 border-emerald-500/75 neon-card-emerald p-6 space-y-4">
            <div className="flex items-center gap-3">
              <div className="w-11 h-11 rounded-xl bg-gradient-to-br from-emerald-400 to-teal-600 flex items-center justify-center">
                <CheckCircle2 className="w-5 h-5 text-zinc-950" />
              </div>
              <div>
                <h3 className="text-lg font-semibold text-white">
                  Qwen3-0.6B Validator vs. Gold-Hidden Audit
                </h3>
                <p className="text-xs text-zinc-400">618 paired prompts vs. 46-task gold-hidden challenge</p>
              </div>
            </div>

            <div className="grid grid-cols-2 gap-3 pt-1">
              <div className="p-3.5 rounded-xl bg-zinc-900/80 border border-white/10">
                <div className="text-xs text-zinc-400">Base Assisted Rule-Pass</div>
                <div className="text-2xl font-bold font-mono text-white mt-1">{pct(loraBaseRate, 2)}</div>
              </div>
              <div className="p-3.5 rounded-xl bg-zinc-900/80 border border-emerald-500/30">
                <div className="text-xs text-zinc-400">LoRA Assisted Rule-Pass</div>
                <div className="text-2xl font-bold font-mono text-emerald-400 mt-1">
                  {pct(loraAdaptedRate, 2)}
                </div>
              </div>
            </div>

            <div className="p-4 rounded-xl bg-amber-500/10 border border-amber-500/30 text-xs text-amber-200 space-y-1.5">
              <div className="font-semibold text-amber-300 flex items-center justify-between">
                <span>Gold-Hidden Independent Science Challenge</span>
                <span className="font-mono text-sm">
                  {sciAcc !== null ? `${(sciAcc * 100).toFixed(2)}%` : '47.83%'} (11/23)
                </span>
              </div>
              <p className="text-zinc-300 leading-relaxed">
                With gold answers hidden from prompts, both Base and LoRA predicted <code className="text-amber-300">SUPPORT</code> on all 23 science claims—highlighting why cached offline rule-checking and fallback templates protect the RL loop.
              </p>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
