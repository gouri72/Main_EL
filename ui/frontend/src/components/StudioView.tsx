import React, { useEffect, useRef, useState } from 'react';
import { animate, stagger } from 'animejs';
import {
  ChevronDown,
  ChevronRight,
  ChevronUp,
  Cpu,
  Download,
  Eye,
  EyeOff,
  GitBranch,
  Lock,
  Pause,
  Play,
  RotateCcw,
  SkipBack,
  SkipForward,
  SlidersHorizontal,
} from 'lucide-react';
import {
  AppConfig,
  DomainFilter,
  QuestionSubmitResponse,
  RoleplayState,
  StepEvent,
  StudioSimulateResponse,
} from '../types';
import { AssistanceLadderSection } from './AssistanceLadderSection';
import { LiveSimView } from './LiveSimView';
import { StudentQuestionSection } from './StudentQuestionSection';

interface StudioViewProps {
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

const PIPELINE_STAGES = [
  { id: 'task_sel', label: '1. Task selection', module: 'data/loader.py :: draw_session' },
  { id: 'dom_id', label: '2. Domain ID', module: 'data/tasks.jsonl :: task["domain"]' },
  { id: 'op_sel', label: '3. Operation selection', module: 'rl/env.py :: _get_current_operation' },
  { id: 'know_est', label: '4. Observable knowledge', module: 'sim/knowledge.py :: estimate' },
  { id: 'state_vec', label: '5. RL state construction', module: 'rl/configured_env.py :: _get_obs' },
  { id: 'mask', label: '6. Action masking', module: 'rl/env.py :: get_valid_actions' },
  { id: 'route_pol', label: '7. Routing policy', module: 'rl/policy.py :: get_action' },
  { id: 'lvl_sel', label: '8. Assistance level', module: 'rl/env.py :: min(req, cap)' },
  { id: 'hint_ret', label: '9. Hint retrieval', module: 'hints_v2.jsonl (offline cache)' },
  { id: 'attempt', label: '10. Learner attempt', module: 'sim/base.py :: Learner.attempt' },
  { id: 'outcome', label: '11. Outcome observation', module: 'rl/env.py :: success/frust/copy' },
  { id: 'know_upd', label: '12. Knowledge update', module: 'sim/knowledge.py :: update' },
  { id: 'reward', label: '13. Reward calculation', module: 'rl/configured_env.py :: step' },
  { id: 'transfer', label: '14. Unaided transfer', module: 'sim/base.py :: Learner.transfer' },
];

const OP_SHORT: Record<string, string> = {
  understand_plan: 'Understand/Plan',
  execute: 'Execute',
  debug_verify: 'Debug/Verify',
  explain: 'Explain',
};

const FAMILY_META: Record<
  'A' | 'B' | 'C',
  { title: string; subtitle: string; eq: string; border: string; cardCls: string; badge: string }
> = {
  A: {
    title: 'Family A',
    subtitle: 'Assistance-Sensitive Transfer Damage',
    eq: 'L>=3 dmg += 0.025*(L-2) (+0.025*dep at L4) · L<=2 win mastery += 0.025*(1-m)',
    border: 'border-cyan-500/75',
    cardCls: 'neon-card-cyan',
    badge: 'bg-cyan-50 text-cyan-800 border-cyan-200',
  },
  B: {
    title: 'Family B',
    subtitle: 'No Direct Transfer Penalty',
    eq: 'No direct transfer_damage · L<=2 win mastery += 0.025*(1-m)',
    border: 'border-purple-500/75',
    cardCls: 'neon-card-purple',
    badge: 'bg-purple-50 text-purple-800 border-purple-200',
  },
  C: {
    title: 'Family C',
    subtitle: 'Forgetting & Practice Recovery',
    eq: 'Before attempt >1: m *= 0.985 · Any win: m += 0.045*(1-m)',
    border: 'border-emerald-500/75',
    cardCls: 'neon-card-emerald',
    badge: 'bg-emerald-50 text-emerald-800 border-emerald-200',
  },
};

const heatColor = (val: number, bin: number) => {
  if (bin === 0) return 'bg-rose-50 text-rose-800 border-rose-200';
  if (bin === 2) return 'bg-emerald-50 text-emerald-800 border-emerald-300';
  return val > 0.501 ? 'bg-cyan-50 text-cyan-800 border-cyan-200' : 'bg-slate-50 text-slate-700 border-slate-200';
};

const binLabel = (bin: number) => (bin === 0 ? 'Low' : bin === 1 ? 'Med' : 'High');

export const StudioView: React.FC<StudioViewProps> = ({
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
  const [studioMode, setStudioMode] = useState<'three_family' | 'single_q'>('three_family');

  // Student Question State (Sections C, D, E, F)
  const [questionText, setQuestionText] = useState<string>('How do I implement counting sort in Python?');
  const [selectedDomain, setSelectedDomain] = useState<'coding' | 'science'>('coding');
  const [selectedOperation, setSelectedOperation] = useState<
    'understand_plan' | 'execute' | 'debug_verify' | 'explain'
  >('execute');
  const [selectedDifficulty, setSelectedDifficulty] = useState<1 | 2 | 3>(3);
  const [defaultProfile, setDefaultProfile] = useState<string>('novice');
  const [defaultPolicy, setDefaultPolicy] = useState<string>('linear_q');
  const [questionResult, setQuestionResult] = useState<QuestionSubmitResponse | null>(null);
  const [roleplay, setRoleplay] = useState<RoleplayState | null>(null);
  const [roleplayBusy, setRoleplayBusy] = useState<boolean>(false);

  // Batch / Session Simulation State
  const [showBatchControls, setShowBatchControls] = useState<boolean>(false);
  const [taskMode, setTaskMode] = useState<'session_8' | 'smoke_4'>('session_8');
  const [simDomain, setSimDomain] = useState<'mixed' | 'coding' | 'science'>('mixed');
  const [seed, setSeed] = useState<number>(42);
  const [freezeEval, setFreezeEval] = useState<boolean>(true);
  const [trainEpisodes, setTrainEpisodes] = useState<number>(300);

  const [famCfg, setFamCfg] = useState<Record<'A' | 'B' | 'C', { profile: string; policy: string }>>({
    A: { profile: 'novice', policy: 'linear_q' },
    B: { profile: 'novice', policy: 'linear_q' },
    C: { profile: 'novice', policy: 'linear_q' },
  });

  const [simData, setSimData] = useState<StudioSimulateResponse | null>(null);
  const [stepIdx, setStepIdx] = useState<number>(0);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [speed, setSpeed] = useState<number>(1);
  const [selectedStageIdx, setSelectedStageIdx] = useState<number>(6); // default 7. Routing policy
  const [stagePlaying, setStagePlaying] = useState<boolean>(false);
  const [focusedFamily, setFocusedFamily] = useState<'A' | 'B' | 'C'>('A');
  const [showHidden, setShowHidden] = useState<Record<'A' | 'B' | 'C', boolean>>({
    A: false,
    B: false,
    C: false,
  });
  const [showTechInspector, setShowTechInspector] = useState<boolean>(true);
  const [busy, setBusy] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const studioRef = useRef<HTMLDivElement>(null);

  const submitStudentQuestion = async (
    explicitTaskId?: string,
    overrides?: {
      qText?: string;
      dom?: 'coding' | 'science';
      op?: 'understand_plan' | 'execute' | 'debug_verify' | 'explain';
      diff?: 1 | 2 | 3;
      cfg?: Record<'A' | 'B' | 'C', { profile: string; policy: string }>;
    }
  ) => {
    const q = (overrides?.qText ?? questionText).trim();
    if (!q) return;
    setBusy(true);
    setIsPlaying(false);
    setError(null);
    const activeCfg = overrides?.cfg ?? famCfg;
    try {
      const res = await fetch('/api/studio/question-submit', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          question_text: q,
          task_id: explicitTaskId ?? null,
          domain: overrides?.dom ?? selectedDomain,
          operation: overrides?.op ?? selectedOperation,
          difficulty: overrides?.diff ?? selectedDifficulty,
          seed,
          train_episodes: trainEpisodes,
          freeze_policy: freezeEval,
          families: {
            A: { ...activeCfg.A, train_episodes: trainEpisodes, freeze_policy: freezeEval },
            B: { ...activeCfg.B, train_episodes: trainEpisodes, freeze_policy: freezeEval },
            C: { ...activeCfg.C, train_episodes: trainEpisodes, freeze_policy: freezeEval },
          },
        }),
      });
      if (!res.ok) throw new Error(await res.text());
      const data: QuestionSubmitResponse = await res.json();
      setQuestionResult(data);
      setRoleplay(data.roleplay);
      if (data.simulation) {
        setSimData(data.simulation);
        // Step on the submitted question itself (last step in 4-task context)
        setStepIdx(Math.max(0, data.simulation.tasks.length - 1));
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Question evaluation failed');
    } finally {
      setBusy(false);
    }
  };

  const runBatchSimulation = async (
    overrideTaskMode = taskMode,
    overrideSeed = seed,
    overrideDomain = simDomain,
    overrideCfg = famCfg,
    overrideFreeze = freezeEval,
    overrideTrainEps = trainEpisodes
  ) => {
    setBusy(true);
    setIsPlaying(false);
    setError(null);
    try {
      const res = await fetch('/api/studio/simulate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          mode: overrideTaskMode,
          seed: overrideSeed,
          domain: overrideDomain === 'mixed' ? null : overrideDomain,
          transfer_repeats: 20,
          families: {
            A: { ...overrideCfg.A, train_episodes: overrideTrainEps, freeze_policy: overrideFreeze },
            B: { ...overrideCfg.B, train_episodes: overrideTrainEps, freeze_policy: overrideFreeze },
            C: { ...overrideCfg.C, train_episodes: overrideTrainEps, freeze_policy: overrideFreeze },
          },
        }),
      });
      if (!res.ok) throw new Error(await res.text());
      const data: StudioSimulateResponse = await res.json();
      setSimData(data);
      setStepIdx(0);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Simulation failed');
    } finally {
      setBusy(false);
    }
  };

  useEffect(() => {
    if (studioMode === 'three_family' && !questionResult) {
      submitStudentQuestion('code_001');
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [studioMode]);

  const handleRoleplayTurn = async (
    action: 'attempt_unaided' | 'request_hint' | 'partial_progress' | 'solved' | 'still_stuck',
    note?: string
  ) => {
    if (!roleplay || roleplayBusy) return;
    setRoleplayBusy(true);
    try {
      const res = await fetch('/api/studio/roleplay-turn', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          roleplay_id: roleplay.roleplay_id,
          student_action: action,
          student_note: note ?? '',
        }),
      });
      if (!res.ok) throw new Error(await res.text());
      const next: RoleplayState = await res.json();
      setRoleplay(next);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Role-play update failed');
    } finally {
      setRoleplayBusy(false);
    }
  };

  const maxSteps = simData?.tasks.length ?? 0;

  useEffect(() => {
    if (!isPlaying || maxSteps === 0) return;
    const ms = Math.round(1400 / speed);
    const timer = setInterval(() => {
      setStepIdx((prev) => {
        if (prev + 1 >= maxSteps) {
          setIsPlaying(false);
          return prev;
        }
        return prev + 1;
      });
    }, ms);
    return () => clearInterval(timer);
  }, [isPlaying, speed, maxSteps]);

  useEffect(() => {
    if (!stagePlaying) return;
    const timer = setInterval(() => {
      setSelectedStageIdx((prev) => {
        if (prev + 1 >= PIPELINE_STAGES.length) {
          setStagePlaying(false);
          return prev;
        }
        return prev + 1;
      });
    }, 1050);
    return () => clearInterval(timer);
  }, [stagePlaying]);

  useEffect(() => {
    if (!studioRef.current || !simData) return;
    const cells = studioRef.current.querySelectorAll('.heat-cell-anim');
    if (cells.length > 0) {
      animate(cells, {
        scale: [0.97, 1],
        duration: 280,
        delay: stagger(18),
        ease: 'outCubic',
      });
    }
  }, [stepIdx, simData]);

  const handleDefaultProfileChange = (prof: string) => {
    setDefaultProfile(prof);
    setFamCfg((prev) => ({
      A: { ...prev.A, profile: prof },
      B: { ...prev.B, profile: prof },
      C: { ...prev.C, profile: prof },
    }));
  };

  const handleDefaultPolicyChange = (pol: string) => {
    setDefaultPolicy(pol);
    setFamCfg((prev) => ({
      A: { ...prev.A, policy: pol },
      B: { ...prev.B, policy: pol },
      C: { ...prev.C, policy: pol },
    }));
  };

  const handleSelectExample = (exId: string) => {
    const ex = config?.examples?.find((e) => e.id === exId);
    if (!ex) return;
    setQuestionText(ex.question);
    setSelectedDomain(ex.domain);
    setSelectedOperation(ex.operation);
    setSelectedDifficulty(ex.difficulty as 1 | 2 | 3);
    submitStudentQuestion(ex.task_id, {
      qText: ex.question,
      dom: ex.domain,
      op: ex.operation,
      diff: ex.difficulty as 1 | 2 | 3,
    });
  };

  const exportTrace = () => {
    if (!simData) return;
    const blob = new Blob([JSON.stringify({ questionResult, simData }, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `humanfirst_3family_seed${simData.seed}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  if (studioMode === 'single_q') {
    return (
      <div>
        <div className="max-w-6xl mx-auto pt-24 px-4 flex justify-end">
          <button
            onClick={() => setStudioMode('three_family')}
            className="px-4 py-1.5 rounded-full text-xs font-mono bg-white border border-slate-300 text-slate-700 hover:bg-slate-50 shadow-sm"
          >
            &larr; Back to 3-Family Synchronized Studio
          </button>
        </div>
        <LiveSimView
          config={config}
          family={family}
          profile={profile}
          policy={policy}
          domain={domain}
          onFamilyChange={onFamilyChange}
          onProfileChange={onProfileChange}
          onPolicyChange={onPolicyChange}
          onDomainChange={onDomainChange}
        />
      </div>
    );
  }

  const focusedTrace = simData?.families[focusedFamily];
  const focusedEvent: StepEvent | null = focusedTrace?.events[stepIdx] ?? null;
  const selectedStageObj = PIPELINE_STAGES[selectedStageIdx] ?? PIPELINE_STAGES[6];

  const getStageStructured = (ev: StepEvent, stageId: string) => {
    const opKBefore = ev.knowledge_before.matrix.find((r) => r.op === ev.op)?.[ev.domain].value ?? 0.5;
    const opKAfter = ev.knowledge_after.matrix.find((r) => r.op === ev.op)?.[ev.domain].value ?? 0.5;
    switch (stageId) {
      case 'task_sel':
        return {
          what: 'Selects base task & paired transfer variant from frozen 300-task pool.',
          input: `Session step ${ev.step}/${ev.total_steps}, seed=${simData?.seed}`,
          output: `${ev.task_id} (D${ev.difficulty}, transfer=${ev.transfer_task_id ?? 'none'})`,
          algo: 'draw_session() deterministic task ordering',
          next: `Task prompt + metadata for ${ev.task_id}`,
        };
      case 'dom_id':
        return {
          what: 'Identifies task domain (Coding MBPP vs Science SciFact).',
          input: `task["domain"] = '${ev.domain}'`,
          output: ev.domain.toUpperCase(),
          algo: 'Binary domain flag (0=coding, 1=science)',
          next: `Domain index -> KnowledgeEstimator & RL obs[0]`,
        };
      case 'op_sel':
        return {
          what: 'Selects target cognitive operation and its hard delivery ceiling.',
          input: `Operation = ${ev.op}`,
          output: `Cap = L${ev.op_cap} · Penalty weight = ${ev.reward.op_penalty}`,
          algo: 'OPERATION_LEVEL_CAPS[op]',
          next: `Valid action mask upper bound L${ev.op_cap}`,
        };
      case 'know_est':
        return {
          what: 'Reads observable Beta(2,2) posterior estimates with zero hidden learner variables.',
          input: `Observable attempt history on (${ev.domain}, ${ev.op})`,
          output: `Domain K=${ev.knowledge_before.domain_estimates[ev.domain].toFixed(3)}, Op K=${opKBefore.toFixed(3)}`,
          algo: 'K = (weighted_success + 2) / (evidence + 4)',
          next: `Discrete bins obs[2], obs[3]`,
        };
      case 'state_vec':
        return {
          what: 'Builds 8-dimensional observable RL observation tuple.',
          input: `Domain, Op, K_bins, Difficulty, Attempts, Help, Frustration`,
          output: `[${ev.obs_before.join(', ')}]`,
          algo: 'ConfiguredEnv._get_obs()',
          next: `State tuple passed to policy.get_action()`,
        };
      case 'mask':
        return {
          what: 'Masks prohibited actions whose assistance level exceeds operation cap.',
          input: `10 discrete actions (0–9), cap=L${ev.op_cap}`,
          output: `Valid=[${ev.valid_actions.join(', ')}], Blocked=${Object.keys(ev.masked_reasons).length} actions`,
          algo: 'a % 5 <= OPERATION_LEVEL_CAPS[op]',
          next: `Filtered valid_actions`,
        };
      case 'route_pol':
        return {
          what: 'Evaluates active policy over valid actions to choose route and requested level.',
          input: `obs=[${ev.obs_before.join(', ')}], policy=${ev.policy_inspector.policy}`,
          output: `Action #${ev.selected_action} -> ${ev.route}, Requested L${ev.requested_level}`,
          algo: ev.policy_inspector.reason,
          next: `Route (${ev.route}) + Requested L${ev.requested_level}`,
        };
      case 'lvl_sel':
        return {
          what: 'Applies operation cap and Stage-1 HUMAN_FIRST bypass when learner succeeds unaided.',
          input: `route=${ev.route}, requested=L${ev.requested_level}, cap=L${ev.op_cap}`,
          output: `capped=L${ev.capped_level}, actual_delivered=L${ev.actual_level}`,
          algo: 'If HUMAN_FIRST & Stage 1 pass -> L0; else capped_level',
          next: `Hint key (${ev.task_id}, ${ev.op}, L${ev.actual_level})`,
        };
      case 'hint_ret':
        return {
          what: 'Fetches pre-validated hint from offline v2 hint bank (0ms, no runtime Qwen).',
          input: `(${ev.task_id}, ${ev.op}, L${ev.actual_level})`,
          output: `Source=${ev.hint.source} · Compliant=${String(ev.hint.compliant)}`,
          algo: 'Offline dictionary lookup on data/hints.jsonl / hints_v2.jsonl',
          next: `Hint payload delivered to Learner`,
        };
      case 'attempt':
        return {
          what: 'Executes stochastic learner dynamics in sim/base.py using seeded RNG.',
          input: `Family ${ev.family}, diff=${ev.difficulty}, level=L${ev.actual_level}`,
          output: `P_stage1=${ev.attempt.prob_stage1_unaided ?? 'skipped'}, eff=${ev.attempt.assistance_effect}, P_assist=${ev.attempt.prob_assisted}`,
          algo: 'P = clip(mastery + 0.13*L*(1-0.35*dep) - 0.10*(diff-1), 0.03, 0.97)',
          next: `Outcome flags (success, time, frustrated, copied, abandoned)`,
        };
      case 'outcome':
        return {
          what: 'Records observable trial outcome without exposing internal mastery/dependence.',
          input: `Learner.attempt() return dictionary`,
          output: `Success=${String(ev.attempt.immediate_success)}, Frustrated=${String(ev.attempt.frustrated)}, Copied=${String(ev.attempt.copied)}`,
          algo: 'Observable event extraction',
          next: `Evidence update input for KnowledgeEstimator & reward()`,
        };
      case 'know_upd':
        return {
          what: 'Updates Beta(2,2) evidence with assistance-level decay weight w_L.',
          input: `Level L${ev.actual_level} weight=${ev.knowledge_after.level_weights[String(ev.actual_level)]}, success=${String(ev.attempt.immediate_success)}`,
          output: `Op K: ${opKBefore.toFixed(3)} -> ${opKAfter.toFixed(3)}`,
          algo: 'L0=1.00, L1=0.80, L2=0.60, L3=0.35, L4=0.15',
          next: `Post-step obs=[${ev.obs_after.join(', ')}]`,
        };
      case 'reward':
        return {
          what: 'Computes step reward using ACTUAL delivered assistance (never requested).',
          input: `success=${String(ev.attempt.immediate_success)}, actual=L${ev.actual_level}, op_pen=${ev.reward.op_penalty}`,
          output: `Step=${ev.reward.step_reward}, Cumulative=${ev.reward.cumulative_reward}`,
          algo: 'progress - op_pen*actual_L - 0.5*I(actual_L==4) + final_transfer',
          next: `Bellman / regression update (if unfrozen)`,
        };
      case 'transfer':
      default:
        return {
          what: 'Measures unaided post-session transfer accuracy across paired variants with zero hints.',
          input: `Pre-transfer=${ev.transfer.pre_transfer}%, repeats=${ev.transfer.repeats}`,
          output: `Current Est=${ev.transfer.current_transfer_est}%, Prob=${ev.transfer.transfer_prob_formula}%, Gain=${ev.transfer.transfer_gain_pp}pp`,
          algo: `Family ${ev.family} transfer equation over ${ev.transfer.repeats} unaided trials`,
          next: `End of episode transfer summary`,
        };
    }
  };

  // Family selection map so the 5-card Assistance Ladder highlights each family's chosen level
  const familySelections: Partial<Record<'A' | 'B' | 'C', { actualLevel: number; requestedLevel: number; route: string }>> = {};
  if (simData) {
    (['A', 'B', 'C'] as const).forEach((fam) => {
      const ev = simData.families[fam]?.events[stepIdx];
      if (ev) {
        familySelections[fam] = {
          actualLevel: ev.actual_level,
          requestedLevel: ev.requested_level,
          route: ev.route,
        };
      }
    });
  }

  return (
    <div ref={studioRef} className="max-w-6xl mx-auto pt-28 pb-24 px-4 space-y-6">
      {/* B. Existing Three-Family Studio Heading */}
      <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
        <div>
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-cyan-50 border border-cyan-200 text-xs font-mono text-cyan-800 mb-2">
            <Cpu className="w-3.5 h-3.5" />
            <span>MODE 2: INTERACTIVE CPU SIMULATION · Seeded RL &amp; Cached Hints</span>
          </div>
          <h2 className="text-2xl sm:text-3xl font-bold text-slate-900">
            Three-Family Synchronized Research Studio
          </h2>
          <p className="text-xs sm:text-sm text-slate-600 mt-1">
            Submit a student question or run an 8-task synchronized episode across behavioral families{' '}
            <strong>A</strong>, <strong>B</strong>, and <strong>C</strong>.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 self-start">
          <div className="flex items-center gap-1 p-1 rounded-full bg-slate-100 border border-slate-200 text-xs font-medium">
            <button
              onClick={() => setStudioMode('three_family')}
              className="px-3.5 py-1.5 rounded-full bg-gradient-to-r from-cyan-500 to-blue-600 text-white font-semibold shadow-sm"
            >
              3-Family Studio
            </button>
            <button
              onClick={() => setStudioMode('single_q')}
              className="px-3.5 py-1.5 rounded-full text-slate-600 hover:text-slate-900"
            >
              1-Question Role-Play
            </button>
          </div>
        </div>
      </div>

      {/* C & D. Student Question Interface + Metadata Controls + Conversational Role-Play */}
      <StudentQuestionSection
        config={config}
        questionText={questionText}
        selectedDomain={selectedDomain}
        selectedOperation={selectedOperation}
        selectedDifficulty={selectedDifficulty}
        defaultProfile={defaultProfile}
        defaultPolicy={defaultPolicy}
        busy={busy}
        questionResult={questionResult}
        roleplay={roleplay}
        roleplayBusy={roleplayBusy}
        onQuestionTextChange={setQuestionText}
        onDomainChange={setSelectedDomain}
        onOperationChange={setSelectedOperation}
        onDifficultyChange={setSelectedDifficulty}
        onDefaultProfileChange={handleDefaultProfileChange}
        onDefaultPolicyChange={handleDefaultPolicyChange}
        onSubmitQuestion={(explicitId) => submitStudentQuestion(explicitId)}
        onClearQuestion={() => {
          setQuestionText('');
          setQuestionResult(null);
          setRoleplay(null);
        }}
        onSelectExample={handleSelectExample}
        onRoleplayTurn={handleRoleplayTurn}
      />

      {/* Collapsible Synchronized Session Playback Controls (8-Task & 4-Task Smoke Fixture) */}
      <div className="rounded-2xl border border-slate-200 bg-white/95 p-3.5 shadow-sm space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <button
            onClick={() => setShowBatchControls(!showBatchControls)}
            className="inline-flex items-center gap-2 text-xs font-bold text-slate-800 hover:text-cyan-700"
          >
            <SlidersHorizontal className="w-3.5 h-3.5 text-cyan-600" />
            <span>
              Multi-Task Synchronized Session &amp; Playback Controls (Step {simData ? stepIdx + 1 : 0}/{maxSteps} · Mode:{' '}
              {simData?.mode ?? 'ready'})
            </span>
            {showBatchControls ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
          </button>

          <div className="flex flex-wrap items-center gap-1.5">
            <button
              onClick={() => setStepIdx((s) => Math.max(0, s - 1))}
              disabled={!simData || stepIdx <= 0}
              className="p-1.5 rounded-full border border-slate-200 bg-white text-slate-700 hover:bg-slate-50 disabled:opacity-40"
              title="Previous Step"
            >
              <SkipBack className="w-3.5 h-3.5" />
            </button>
            <button
              onClick={() => {
                if (stepIdx + 1 >= maxSteps) setStepIdx(0);
                setIsPlaying(!isPlaying);
              }}
              disabled={!simData || maxSteps === 0}
              className="inline-flex items-center gap-1 px-3 py-1 rounded-full border border-slate-300 bg-white text-slate-800 text-xs font-semibold hover:bg-slate-50 disabled:opacity-40"
            >
              {isPlaying ? <Pause className="w-3 h-3" /> : <Play className="w-3 h-3 fill-current" />}
              <span>{isPlaying ? 'Pause' : 'Play'}</span>
            </button>
            <button
              onClick={() => setStepIdx((s) => Math.min(maxSteps - 1, s + 1))}
              disabled={!simData || stepIdx + 1 >= maxSteps}
              className="p-1.5 rounded-full border border-slate-200 bg-white text-slate-700 hover:bg-slate-50 disabled:opacity-40"
              title="Next Step"
            >
              <SkipForward className="w-3.5 h-3.5" />
            </button>
            <button
              onClick={exportTrace}
              disabled={!simData}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full border border-slate-200 bg-slate-50 text-[11px] font-mono text-slate-700 hover:bg-slate-100"
            >
              <Download className="w-3 h-3" />
              <span>Export JSON</span>
            </button>
          </div>
        </div>

        {showBatchControls && (
          <div className="flex flex-wrap items-center gap-2 pt-2 border-t border-slate-100 text-xs font-mono">
            <select
              aria-label="Task Sequence Mode"
              value={taskMode}
              onChange={(e) => setTaskMode(e.target.value as 'session_8' | 'smoke_4')}
              className="rounded-full bg-slate-50 border border-slate-200 px-3 py-1.5 text-slate-800 font-semibold"
            >
              <option value="session_8">8-Task RL Session</option>
              <option value="smoke_4">4-Task Smoke Fixture (code_001, sci_001, code_002, code_150)</option>
            </select>

            {taskMode === 'session_8' && (
              <select
                aria-label="Domain Filter"
                value={simDomain}
                onChange={(e) => setSimDomain(e.target.value as 'mixed' | 'coding' | 'science')}
                className="rounded-full bg-slate-50 border border-slate-200 px-3 py-1.5 text-cyan-800 font-semibold"
              >
                <option value="mixed">Mixed Coding + Science</option>
                <option value="coding">Coding Only (MBPP)</option>
                <option value="science">Science Only (SciFact)</option>
              </select>
            )}

            <label className="inline-flex items-center gap-1.5 bg-slate-50 border border-slate-200 rounded-full px-3 py-1">
              <span className="text-slate-500">Seed:</span>
              <input
                type="number"
                value={seed}
                min={0}
                max={99999}
                onChange={(e) => setSeed(Number(e.target.value) || 0)}
                className="w-14 bg-transparent text-slate-900 font-semibold focus:outline-none"
              />
            </label>

            <label className="inline-flex items-center gap-1.5 bg-slate-50 border border-slate-200 rounded-full px-3 py-1">
              <span className="text-slate-500">Train Eps:</span>
              <select
                value={trainEpisodes}
                onChange={(e) => setTrainEpisodes(Number(e.target.value))}
                className="bg-transparent text-slate-900 font-semibold focus:outline-none"
              >
                <option value={0}>0 (Untrained)</option>
                <option value={200}>200</option>
                <option value={300}>300</option>
                <option value={1000}>1000</option>
              </select>
            </label>

            <button
              onClick={() => setFreezeEval(!freezeEval)}
              className={`px-3 py-1.5 rounded-full border font-medium ${
                freezeEval ? 'bg-emerald-50 border-emerald-300 text-emerald-800' : 'bg-amber-50 border-amber-300 text-amber-800'
              }`}
            >
              {freezeEval ? 'Frozen Eval' : 'Online Learning'}
            </button>

            <select
              aria-label="Playback Speed"
              value={speed}
              onChange={(e) => setSpeed(Number(e.target.value))}
              className="rounded-full bg-slate-50 border border-slate-200 px-2.5 py-1 text-slate-700"
            >
              <option value={0.5}>0.5x</option>
              <option value={1}>1x</option>
              <option value={2}>2x</option>
            </select>

            <button
              onClick={() => runBatchSimulation()}
              disabled={busy}
              className="inline-flex items-center gap-1.5 px-4 py-1.5 rounded-full font-sans font-semibold bg-gradient-to-r from-cyan-500 to-blue-600 text-white shadow-sm hover:brightness-105 disabled:opacity-50"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              <span>Run Batch Session</span>
            </button>
          </div>
        )}
      </div>

      {error && (
        <div className="rounded-xl border border-rose-300 bg-rose-50 px-4 py-3 text-xs text-rose-800">
          {error}
        </div>
      )}

      {/* E. Five Assistance-Level Cards (L0-L4) */}
      {questionResult && (
        <AssistanceLadderSection
          ladder={questionResult.ladder}
          operation={questionResult.operation}
          opCap={questionResult.op_cap}
          questionMode={questionResult.question_mode}
          familySelections={familySelections}
          activeRoleplayLevel={roleplay?.current_level ?? null}
        />
      )}

      {/* F. Three Synchronized Simulator Family Panels (A, B, C) */}
      <section className="space-y-3">
        <div className="rounded-2xl border border-slate-200 bg-white px-4 py-3 shadow-xs flex flex-col sm:flex-row sm:items-center justify-between gap-2">
          <div>
            <h3 className="text-base font-bold text-slate-900">
              F. Three Synchronized Simulator Panels (Family A, Family B, Family C)
            </h3>
            <p className="text-xs text-slate-600">
              Question &rarr; [Family A | B | C] &rarr; KnowledgeEstimator &rarr; Policy Decision &rarr; Assistance &rarr; Outcome &rarr; Update. Differences come strictly from histories, profiles, policies &amp; family rules.
            </p>
          </div>
          {simData && (
            <button
              onClick={() => runBatchSimulation()}
              className="px-3 py-1 rounded-full bg-slate-100 hover:bg-slate-200 text-[11px] font-mono text-slate-800 font-semibold self-start sm:self-center"
            >
              Re-run With Family A/B/C Profiles
            </button>
          )}
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
          {(['A', 'B', 'C'] as const).map((fam) => {
            const meta = FAMILY_META[fam];
            const trace = simData?.families[fam];
            const ev = trace?.events[stepIdx];
            const km = ev?.knowledge_after;
            const kmBefore = ev?.knowledge_before;
            const priv = ev?.researcher_private_state;
            const isFocused = focusedFamily === fam;
            const opKBefore = kmBefore?.matrix.find((r) => r.op === ev?.op)?.[ev?.domain ?? 'coding'].value;
            const opKAfter = km?.matrix.find((r) => r.op === ev?.op)?.[ev?.domain ?? 'coding'].value;

            return (
              <div
                key={fam}
                onClick={() => setFocusedFamily(fam)}
                className={`rounded-2xl border-2 ${meta.border} ${meta.cardCls} p-4 space-y-3 cursor-pointer transition-all ${
                  isFocused ? 'ring-2 ring-cyan-400/60 ring-offset-2 ring-offset-white' : ''
                }`}
              >
                {/* Header */}
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <div className="flex items-center gap-2">
                      <h3 className="text-base font-bold text-slate-900">{meta.title}</h3>
                      <span className={`text-[10px] font-mono px-2 py-0.5 rounded-full border ${meta.badge}`}>
                        Behavioral Model
                      </span>
                    </div>
                    <p className="text-xs font-medium text-slate-700 mt-0.5">{meta.subtitle}</p>
                    <p className="text-[10px] font-mono text-slate-500 mt-0.5">{meta.eq}</p>
                  </div>
                  <button
                    onClick={(e) => {
                      e.stopPropagation();
                      setFocusedFamily(fam);
                    }}
                    className={`px-2 py-0.5 rounded-full text-[10px] font-mono border ${
                      isFocused ? 'bg-slate-900 text-white border-slate-900' : 'bg-white text-slate-600 border-slate-300'
                    }`}
                  >
                    {isFocused ? 'Inspecting' : 'Inspect'}
                  </button>
                </div>

                {/* Independent Profile & Policy Dropdowns */}
                <div className="grid grid-cols-2 gap-2" onClick={(e) => e.stopPropagation()}>
                  <select
                    aria-label={`Family ${fam} Profile`}
                    value={famCfg[fam].profile}
                    onChange={(e) =>
                      setFamCfg((prev) => ({ ...prev, [fam]: { ...prev[fam], profile: e.target.value } }))
                    }
                    className="rounded-lg bg-white border border-slate-200 px-2.5 py-1.5 text-[11px] font-mono text-slate-800 font-semibold"
                  >
                    {(config?.profiles ?? []).map((p) => (
                      <option key={p.id} value={p.id}>
                        {p.name} ({p.mastery}/{p.dependence})
                      </option>
                    ))}
                  </select>

                  <select
                    aria-label={`Family ${fam} Policy`}
                    value={famCfg[fam].policy}
                    onChange={(e) =>
                      setFamCfg((prev) => ({ ...prev, [fam]: { ...prev[fam], policy: e.target.value } }))
                    }
                    className="rounded-lg bg-white border border-slate-200 px-2.5 py-1.5 text-[11px] font-mono text-purple-800 font-semibold"
                  >
                    {(config?.policies ?? []).map((p) => (
                      <option key={p.id} value={p.id}>
                        {p.name}
                      </option>
                    ))}
                  </select>
                </div>

                {ev && trace ? (
                  <>
                    {/* Routing + Requested vs Actual Delivered Assistance + Reward */}
                    <div className="grid grid-cols-3 gap-2 text-center font-mono text-xs">
                      <div className="rounded-xl bg-white border border-slate-200 p-2">
                        <div className="text-[10px] text-slate-500">Decision</div>
                        <div className="font-bold text-slate-900">
                          {ev.route === 'HUMAN_FIRST' ? 'HF' : 'AI'} · L{ev.actual_level}
                        </div>
                        <div className="text-[10px] text-slate-500">Req L{ev.requested_level}</div>
                      </div>
                      <div className="rounded-xl bg-white border border-slate-200 p-2">
                        <div className="text-[10px] text-slate-500">Outcome / Rw</div>
                        <div className={`font-bold ${ev.attempt.immediate_success ? 'text-emerald-700' : 'text-rose-600'}`}>
                          {ev.attempt.immediate_success ? 'PASS' : 'FAIL'}
                        </div>
                        <div className="text-[10px] text-cyan-700">r={ev.reward.step_reward}</div>
                      </div>
                      <div className="rounded-xl bg-white border border-slate-200 p-2">
                        <div className="text-[10px] text-slate-500">Transfer</div>
                        <div className="font-bold text-emerald-700">{trace.summary.post_transfer}%</div>
                        <div
                          className={`text-[10px] font-semibold ${
                            trace.summary.transfer_gain_pp >= 0 ? 'text-emerald-700' : 'text-rose-600'
                          }`}
                        >
                          {trace.summary.transfer_gain_pp >= 0 ? '+' : ''}
                          {trace.summary.transfer_gain_pp} pp
                        </div>
                      </div>
                    </div>

                    {/* 8D Observable State & Knowledge Update Line */}
                    <div className="rounded-xl bg-white border border-slate-200 px-2.5 py-2 text-[10px] font-mono text-slate-700 space-y-1">
                      <div className="flex justify-between">
                        <span>8D State: [{ev.obs_after.join(', ')}]</span>
                        <span className="text-cyan-700 font-semibold">
                          OpK: {opKBefore?.toFixed(2)} &rarr; {opKAfter?.toFixed(2)}
                        </span>
                      </div>
                      <div className="text-slate-600 line-clamp-2">
                        <strong>Hint ({ev.hint.source}):</strong> {ev.hint.text}
                      </div>
                    </div>

                    {/* Step Outcomes History Strip */}
                    <div className="flex flex-wrap items-center gap-1">
                      {trace.events.map((stepEv, i) => (
                        <button
                          key={stepEv.step}
                          onClick={(e) => {
                            e.stopPropagation();
                            setStepIdx(i);
                          }}
                          className={`px-2 py-0.5 rounded text-[10px] font-mono border ${
                            i === stepIdx ? 'ring-2 ring-slate-900 font-bold ' : ''
                          }${
                            stepEv.attempt.immediate_success
                              ? 'bg-emerald-50 border-emerald-300 text-emerald-800'
                              : 'bg-rose-50 border-rose-300 text-rose-700'
                          }`}
                        >
                          {stepEv.step}:L{stepEv.actual_level}
                        </button>
                      ))}
                    </div>

                    {/* Dynamic 4x2 Domain x Operation Knowledge Heatmap */}
                    {km && (
                      <div className="rounded-xl bg-white border border-slate-200 p-2.5 space-y-1.5">
                        <div className="flex items-center justify-between text-[10px] font-mono text-slate-500">
                          <span className="font-semibold text-slate-700">Coding vs Science K</span>
                          <span>Dom: C={km.domain_estimates.coding.toFixed(2)} · S={km.domain_estimates.science.toFixed(2)}</span>
                        </div>
                        <div className="grid grid-cols-3 gap-1 text-[10px] font-mono font-semibold text-slate-500 px-1">
                          <span>Op</span>
                          <span className="text-center">Coding</span>
                          <span className="text-center">Science</span>
                        </div>
                        {km.matrix.map((row) => (
                          <div key={row.op} className="grid grid-cols-3 gap-1 items-center text-[10px] font-mono">
                            <span className="text-slate-700 truncate font-medium">{OP_SHORT[row.op]}</span>
                            <div className={`heat-cell-anim rounded px-1 py-0.5 border text-center ${heatColor(row.coding.value, row.coding.bin)}`}>
                              {row.coding.value.toFixed(2)} ({binLabel(row.coding.bin)})
                            </div>
                            <div className={`heat-cell-anim rounded px-1 py-0.5 border text-center ${heatColor(row.science.value, row.science.bin)}`}>
                              {row.science.value.toFixed(2)} ({binLabel(row.science.bin)})
                            </div>
                          </div>
                        ))}
                      </div>
                    )}

                    {/* Researcher-Only Hidden State (Strictly isolated from RL policy) */}
                    <div onClick={(e) => e.stopPropagation()}>
                      <button
                        onClick={() => setShowHidden((p) => ({ ...p, [fam]: !p[fam] }))}
                        className="w-full flex items-center justify-between px-3 py-1.5 rounded-lg bg-slate-100 hover:bg-slate-200/70 text-[11px] font-mono text-slate-700 transition-colors"
                      >
                        <span className="flex items-center gap-1.5">
                          {showHidden[fam] ? (
                            <Eye className="w-3.5 h-3.5 text-purple-600" />
                          ) : (
                            <EyeOff className="w-3.5 h-3.5 text-slate-500" />
                          )}
                          <span>Researcher-Only Hidden State (Sealed)</span>
                        </span>
                        <span>{showHidden[fam] ? 'Hide' : 'Show'}</span>
                      </button>
                      {showHidden[fam] && priv && (
                        <div className="mt-1.5 rounded-lg bg-purple-50/70 border border-purple-200 p-2.5 text-[11px] font-mono text-purple-950 grid grid-cols-2 gap-1.5">
                          <div>Init Mastery: <strong>{priv.initial_mastery}%</strong></div>
                          <div>Curr Mastery: <strong>{priv.current_mastery}%</strong></div>
                          <div>Dependence: <strong>{priv.dependence}%</strong></div>
                          <div>Transfer Dmg: <strong className="text-rose-700">{priv.transfer_damage}%</strong></div>
                        </div>
                      )}
                    </div>
                  </>
                ) : (
                  <div className="rounded-xl bg-white border border-slate-200 p-4 text-xs text-slate-500 text-center">
                    Submit a Mode A dataset task above or click Run Batch Session to run Family {fam}.
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </section>

      {/* G. Clickable 14-Stage Assistance Pipeline */}
      <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <GitBranch className="w-4 h-4 text-cyan-600" />
            <h3 className="text-sm font-bold text-slate-900">
              G. Clickable 14-Stage RL &amp; Assistance Pipeline
            </h3>
          </div>
          <div className="flex items-center gap-1.5">
            <button
              onClick={() => {
                setStagePlaying(false);
                setSelectedStageIdx((i) => Math.max(0, i - 1));
              }}
              disabled={selectedStageIdx <= 0}
              className="p-1.5 rounded-full border border-slate-200 text-slate-700 hover:bg-slate-50 disabled:opacity-40"
              title="Prev Stage"
            >
              <SkipBack className="w-3.5 h-3.5" />
            </button>
            <button
              onClick={() => {
                if (selectedStageIdx + 1 >= PIPELINE_STAGES.length) setSelectedStageIdx(0);
                setStagePlaying(!stagePlaying);
              }}
              className="inline-flex items-center gap-1 px-3 py-1 rounded-full bg-gradient-to-r from-cyan-500 to-blue-600 text-white text-xs font-semibold"
            >
              {stagePlaying ? <Pause className="w-3 h-3" /> : <Play className="w-3 h-3 fill-current" />}
              <span>{stagePlaying ? 'Pause' : 'Play'}</span>
            </button>
            <button
              onClick={() => {
                setStagePlaying(false);
                setSelectedStageIdx((i) => Math.min(PIPELINE_STAGES.length - 1, i + 1));
              }}
              disabled={selectedStageIdx + 1 >= PIPELINE_STAGES.length}
              className="p-1.5 rounded-full border border-slate-200 text-slate-700 hover:bg-slate-50 disabled:opacity-40"
              title="Next Stage"
            >
              <SkipForward className="w-3.5 h-3.5" />
            </button>
            <button
              onClick={() => {
                setStagePlaying(false);
                setSelectedStageIdx(0);
              }}
              className="p-1.5 rounded-full border border-slate-200 text-slate-700 hover:bg-slate-50"
              title="Reset Stage"
            >
              <RotateCcw className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {PIPELINE_STAGES.map((st, i) => {
            const active = selectedStageIdx === i;
            return (
              <React.Fragment key={st.id}>
                <button
                  onClick={() => {
                    setStagePlaying(false);
                    setSelectedStageIdx(i);
                  }}
                  className={`px-2.5 py-1 rounded-full text-[11px] font-mono border transition-all ${
                    active
                      ? 'bg-gradient-to-r from-cyan-500 to-blue-600 text-white border-transparent font-semibold shadow-sm'
                      : i < selectedStageIdx
                      ? 'bg-cyan-50 text-cyan-800 border-cyan-300'
                      : 'bg-slate-50 text-slate-700 border-slate-200 hover:border-cyan-400'
                  }`}
                >
                  {st.label}
                </button>
                {i < PIPELINE_STAGES.length - 1 && (
                  <ChevronRight
                    className={`w-3 h-3 shrink-0 ${i < selectedStageIdx ? 'text-cyan-600 animate-pulse' : 'text-slate-300'}`}
                  />
                )}
              </React.Fragment>
            );
          })}
        </div>

        {focusedEvent && (() => {
          const detail = getStageStructured(focusedEvent, selectedStageObj.id);
          return (
            <div className="rounded-xl bg-slate-50 border border-slate-200 p-4 space-y-2.5 text-xs">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="font-bold text-slate-900">
                  {selectedStageObj.label} (Family {focusedFamily} · Step {focusedEvent.step}): {detail.what}
                </div>
                <span className="font-mono text-[11px] text-purple-800 bg-purple-50 border border-purple-200 px-2.5 py-0.5 rounded-full">
                  {selectedStageObj.module}
                </span>
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2 font-mono text-[11px]">
                <div className="rounded-lg bg-white border border-slate-200 p-2.5">
                  <div className="text-[10px] text-slate-500 uppercase">Input</div>
                  <div className="text-slate-800 mt-0.5 break-words">{detail.input}</div>
                </div>
                <div className="rounded-lg bg-white border border-slate-200 p-2.5">
                  <div className="text-[10px] text-slate-500 uppercase">Output</div>
                  <div className="text-cyan-800 font-semibold mt-0.5 break-words">{detail.output}</div>
                </div>
                <div className="rounded-lg bg-white border border-slate-200 p-2.5">
                  <div className="text-[10px] text-slate-500 uppercase">Algorithm / Rule</div>
                  <div className="text-slate-700 mt-0.5 break-words">{detail.algo}</div>
                </div>
                <div className="rounded-lg bg-white border border-slate-200 p-2.5">
                  <div className="text-[10px] text-slate-500 uppercase">Next Stage Input</div>
                  <div className="text-emerald-800 mt-0.5 break-words">{detail.next}</div>
                </div>
              </div>
            </div>
          );
        })()}
      </section>

      {/* H, I, J: Deep Technical Inspector, Knowledge & Policy Charts, Reward & Transfer Evaluation */}
      {focusedEvent && simData && (
        <div className="space-y-6">
          {/* H. Detailed Technical Inspection Panel (Collapsible) */}
          <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm space-y-4">
            <button
              onClick={() => setShowTechInspector(!showTechInspector)}
              className="w-full flex items-center justify-between text-left"
            >
              <div>
                <h3 className="text-sm font-bold text-slate-900">
                  H. Detailed Technical Inspection · Family {focusedFamily} · Step {focusedEvent.step} ({focusedEvent.task_id})
                </h3>
                <p className="text-xs text-slate-600">
                  8D Observable RL State + Operation-Aware Action Masking Matrix (0–9)
                </p>
              </div>
              {showTechInspector ? <ChevronUp className="w-4 h-4 text-slate-500" /> : <ChevronDown className="w-4 h-4 text-slate-500" />}
            </button>

            {showTechInspector && (
              <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 pt-2 border-t border-slate-100">
                <div className="lg:col-span-6 space-y-3">
                  <div className="text-xs font-bold text-slate-800">8-Feature Observable RL State (Zero Private Vars)</div>
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs font-mono">
                    {focusedEvent.obs_after.map((val, idx) => (
                      <div key={idx} className="rounded-xl bg-slate-50 border border-slate-200 p-2.5">
                        <div className="text-[10px] text-slate-500 truncate">{focusedEvent.state_labels[idx]}</div>
                        <div className="text-sm font-bold text-slate-900 mt-0.5">
                          {focusedEvent.obs_before[idx]} &rarr; <span className="text-cyan-700">{val}</span>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>

                <div className="lg:col-span-6 space-y-2.5">
                  <div className="text-xs font-bold text-slate-800">
                    Action Masking Matrix · Op <code className="font-mono text-purple-700">{focusedEvent.op}</code> cap L{focusedEvent.op_cap}
                  </div>
                  {[
                    { routeName: 'HUMAN_FIRST (0–4)', offset: 0 },
                    { routeName: 'AI_FIRST (5–9)', offset: 5 },
                  ].map((row) => (
                    <div key={row.offset} className="space-y-1">
                      <div className="text-[10px] font-mono font-semibold text-slate-500">{row.routeName}</div>
                      <div className="grid grid-cols-5 gap-1.5 font-mono text-[11px]">
                        {[0, 1, 2, 3, 4].map((lvl) => {
                          const actId = row.offset + lvl;
                          const isValid = focusedEvent.valid_actions.includes(actId);
                          const isSelected = focusedEvent.selected_action === actId;
                          const qScore = focusedEvent.policy_inspector.scores[actId];
                          return (
                            <div
                              key={actId}
                              className={`rounded-lg p-1.5 border text-center ${
                                !isValid
                                  ? 'bg-slate-100 border-slate-200 text-slate-400 opacity-75'
                                  : isSelected
                                  ? 'bg-amber-100 border-amber-500 text-amber-950 font-bold shadow-xs'
                                  : 'bg-slate-50 border-slate-200 text-slate-700'
                              }`}
                            >
                              <div className="flex items-center justify-center gap-0.5">
                                {!isValid && <Lock className="w-2.5 h-2.5 text-slate-400" />}
                                <span>a{actId}(L{lvl})</span>
                              </div>
                              <div className="text-[9px] text-slate-500">
                                {qScore !== null && qScore !== undefined ? `Q=${qScore}` : !isValid ? 'Cap Lock' : 'Valid'}
                              </div>
                            </div>
                          );
                        })}
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </section>

          {/* I. Knowledge Evolution & Policy Decision Charts */}
          <section className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className="rounded-2xl border-2 border-purple-500/70 neon-card-purple p-5 space-y-3">
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-bold text-slate-900">
                  I. Policy Decision Inspector · {focusedEvent.policy_inspector.policy}
                </h3>
                <span className="text-[11px] font-mono px-2.5 py-0.5 rounded-full bg-purple-100 text-purple-900 border border-purple-200">
                  {focusedEvent.policy_inspector.frozen ? 'Frozen Eval' : 'Training Active'}
                </span>
              </div>
              <p className="text-xs text-slate-700 bg-white rounded-xl border border-slate-200 p-3">
                {focusedEvent.policy_inspector.reason}
              </p>
              <div className="space-y-1.5">
                <div className="text-[11px] font-mono text-slate-500 font-semibold">Valid Action Score / Q-Value Profile</div>
                <div className="space-y-1">
                  {focusedEvent.policy_inspector.scores.map((sc, aId) => {
                    const isValid = focusedEvent.valid_actions.includes(aId);
                    if (!isValid || sc === null || sc === undefined) return null;
                    const norm = Math.max(8, Math.min(100, 50 + sc * 25));
                    return (
                      <div key={aId} className="flex items-center gap-2 text-[11px] font-mono">
                        <span className="w-16 text-slate-700">
                          {aId < 5 ? `HF L${aId}` : `AI L${aId - 5}`}
                        </span>
                        <div className="flex-1 h-2.5 rounded-full bg-white border border-slate-200 overflow-hidden">
                          <div
                            className={`h-full ${
                              focusedEvent.selected_action === aId
                                ? 'bg-gradient-to-r from-cyan-500 to-blue-600'
                                : 'bg-purple-300'
                            }`}
                            style={{ width: `${norm}%` }}
                          />
                        </div>
                        <span className="w-14 text-right text-slate-800 font-semibold">{sc}</span>
                      </div>
                    );
                  })}
                </div>
              </div>
            </div>

            <div className="rounded-2xl border-2 border-cyan-500/70 neon-card-cyan p-5 space-y-3">
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-bold text-slate-900">
                  Knowledge Evolution Trajectory Across Session ({focusedFamily})
                </h3>
                <span className="text-[11px] font-mono text-cyan-800">Beta(2,2) Coding vs Science</span>
              </div>
              <svg viewBox="0 0 420 120" className="w-full h-36 bg-white rounded-xl border border-slate-200 p-2">
                {[0.25, 0.5, 0.75, 1.0].map((v) => {
                  const y = 105 - v * 90;
                  return (
                    <g key={v}>
                      <line x1="28" y1={y} x2="408" y2={y} stroke="#e2e8f0" strokeWidth="1" />
                      <text x="4" y={y + 3} fontSize="8" fill="#64748b">{v.toFixed(2)}</text>
                    </g>
                  );
                })}
                {(['coding', 'science'] as const).map((domKey) => {
                  const evs = focusedTrace?.events ?? [];
                  if (evs.length === 0) return null;
                  const stroke = domKey === 'coding' ? '#0891b2' : '#9333ea';
                  const pts = [
                    { x: 35, y: 105 - evs[0].knowledge_before.domain_estimates[domKey] * 90 },
                    ...evs.map((e, i) => ({
                      x: 35 + ((i + 1) / evs.length) * 368,
                      y: 105 - e.knowledge_after.domain_estimates[domKey] * 90,
                    })),
                  ];
                  const d = pts.map((p, idx) => `${idx === 0 ? 'M' : 'L'} ${p.x.toFixed(1)} ${p.y.toFixed(1)}`).join(' ');
                  return (
                    <g key={domKey}>
                      <path d={d} fill="none" stroke={stroke} strokeWidth="2.2" />
                      {pts.map((p, i) => (
                        <circle key={i} cx={p.x} cy={p.y} r={i === stepIdx + 1 ? 4 : 2.3} fill={stroke} />
                      ))}
                    </g>
                  );
                })}
              </svg>
              <div className="flex items-center justify-between text-[11px] font-mono text-slate-600">
                <span className="text-cyan-700 font-semibold">● Observable Coding K</span>
                <span className="text-purple-700 font-semibold">● Observable Science K</span>
              </div>
            </div>
          </section>

          {/* J. Reward & Transfer Evaluation */}
          <section className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className="rounded-2xl border-2 border-emerald-500/70 neon-card-emerald p-5 space-y-3">
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-bold text-slate-900">
                  J. Reward Decomposition (Actual Level L{focusedEvent.actual_level})
                </h3>
                <span className="text-sm font-mono font-bold text-emerald-700">
                  Cumulative: {focusedEvent.reward.cumulative_reward}
                </span>
              </div>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs font-mono">
                <div className="rounded-xl bg-white border border-slate-200 p-2.5">
                  <div className="text-[10px] text-slate-500">Progress (+1.0)</div>
                  <div className="font-bold text-emerald-700">+{focusedEvent.reward.progress_term}</div>
                </div>
                <div className="rounded-xl bg-white border border-slate-200 p-2.5">
                  <div className="text-[10px] text-slate-500">Takeover Penalty</div>
                  <div className="font-bold text-amber-700">{focusedEvent.reward.takeover_term}</div>
                </div>
                <div className="rounded-xl bg-white border border-slate-200 p-2.5">
                  <div className="text-[10px] text-slate-500">Full L4 Penalty</div>
                  <div className="font-bold text-rose-700">{focusedEvent.reward.full_assist_term}</div>
                </div>
                <div className="rounded-xl bg-white border border-slate-200 p-2.5">
                  <div className="text-[10px] text-slate-500">Transfer (+2.0*Delta)</div>
                  <div className="font-bold text-cyan-700">{focusedEvent.reward.transfer_term}</div>
                </div>
              </div>
            </div>

            <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm space-y-2">
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-bold text-slate-900">
                  Unaided Transfer Evaluation Across Families A, B, C
                </h3>
                <div className="flex items-center gap-3 text-[11px] font-mono">
                  <span className="text-cyan-700 font-semibold">● A</span>
                  <span className="text-purple-700 font-semibold">● B</span>
                  <span className="text-emerald-700 font-semibold">● C</span>
                </div>
              </div>
              <svg viewBox="0 0 420 120" className="w-full h-32 bg-slate-50 rounded-xl border border-slate-200 p-2">
                {[0, 25, 50, 75, 100].map((yVal) => {
                  const y = 105 - (yVal / 100) * 90;
                  return (
                    <g key={yVal}>
                      <line x1="28" y1={y} x2="408" y2={y} stroke="#e2e8f0" strokeWidth="1" />
                      <text x="4" y={y + 3} fontSize="8" fill="#64748b">{yVal}%</text>
                    </g>
                  );
                })}
                {(['A', 'B', 'C'] as const).map((fam) => {
                  const evs = simData.families[fam]?.events ?? [];
                  if (evs.length === 0) return null;
                  const stroke = fam === 'A' ? '#0891b2' : fam === 'B' ? '#9333ea' : '#059669';
                  const pts = [
                    { x: 35, y: 105 - (evs[0].transfer.pre_transfer / 100) * 90 },
                    ...evs.map((e, i) => ({
                      x: 35 + ((i + 1) / evs.length) * 368,
                      y: 105 - (e.transfer.current_transfer_est / 100) * 90,
                    })),
                  ];
                  const d = pts.map((p, idx) => `${idx === 0 ? 'M' : 'L'} ${p.x.toFixed(1)} ${p.y.toFixed(1)}`).join(' ');
                  return (
                    <g key={fam}>
                      <path d={d} fill="none" stroke={stroke} strokeWidth="2.2" />
                      {pts.map((p, i) => (
                        <circle key={i} cx={p.x} cy={p.y} r={i === stepIdx + 1 ? 4 : 2.3} fill={stroke} />
                      ))}
                    </g>
                  );
                })}
              </svg>
            </div>
          </section>
        </div>
      )}
    </div>
  );
};
