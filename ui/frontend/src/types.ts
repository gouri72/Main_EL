export type TabId = 'overview' | 'studio' | 'llm' | 'benchmarks';
export type DomainFilter = 'coding' | 'science' | 'mixed';
export type StudentResponseType = 'clueless' | 'fully_wrong' | 'partially_correct' | 'full_correct';

export interface FamilyConfig {
  id: 'A' | 'B' | 'C';
  name: string;
  description: string;
}

export interface ProfileConfig {
  id: string;
  name: string;
  mastery: number;
  dependence: number;
  description: string;
}

export interface PolicyConfig {
  id: string;
  name: string;
  kind: 'RL' | 'Baseline' | 'Ablation';
  recorded_in_benchmark?: boolean;
  description: string;
}

export interface OperationConfig {
  id: string;
  cap: number;
  penalty: number;
}

export interface StudentExampleItem {
  id: string;
  task_id: string;
  label: string;
  question: string;
  domain: 'coding' | 'science';
  operation: 'understand_plan' | 'execute' | 'debug_verify' | 'explain';
  difficulty: number;
}

export interface AppConfig {
  families: FamilyConfig[];
  profiles: ProfileConfig[];
  policies: PolicyConfig[];
  operations: OperationConfig[];
  execution_modes: {
    colab_replay: boolean;
    interactive_cpu_sim: boolean;
    live_llm_available: boolean;
  };
  examples?: StudentExampleItem[];
}

export interface TaskCatalogItem {
  task_id: string;
  domain: 'coding' | 'science';
  difficulty: number;
  operations: string[];
  transfer_task_id: string;
  prompt_preview: string;
}

export interface HintItem {
  fetched: boolean;
  task_id: string;
  op: string;
  level: number;
  source: string;
  bank?: string;
  text: string;
  compliant: boolean;
  compliance_flag: boolean;
  leakage_flag: boolean;
  reasons: string[];
  leak_why: string[];
  cached_latency_ms: number;
  requested_level?: number;
  served_fallback?: boolean;
  capped_by_op?: boolean;
  purpose?: string;
  max_new_tokens?: number;
  rule_text?: string;
  blocked_by_cap?: boolean;
  cap_reason?: string;
  rules_yaml?: Record<string, any>;
  answer_conditioned?: boolean;
  extra_conditioning?: string | null;
}

export interface KnowledgeCell {
  value: number;
  bin: number;
  weighted_success: number;
  evidence: number;
  attempts: number;
}

export interface KnowledgeMatrixRow {
  op: 'understand_plan' | 'execute' | 'debug_verify' | 'explain';
  coding: KnowledgeCell;
  science: KnowledgeCell;
}

export interface KnowledgeSnapshot {
  matrix: KnowledgeMatrixRow[];
  domain_estimates: {
    coding: number;
    science: number;
  };
  level_weights: Record<string, number>;
}

export interface PolicyInspectorData {
  policy: string;
  chosen_action: number;
  chosen_route: 'HUMAN_FIRST' | 'AI_FIRST';
  chosen_level: number;
  valid_actions: number[];
  frozen: boolean;
  is_training: boolean;
  type: string;
  scores: (number | null)[];
  reason: string;
  alpha?: number;
  gamma?: number;
  epsilon?: number;
  features?: number[];
  scales?: number[];
  chosen_weights?: number[];
  bonus_applied?: boolean;
  exploit_scores?: (number | null)[];
  uncertainty_scores?: (number | null)[];
}

export interface StepEvent {
  step: number;
  total_steps: number;
  family: 'A' | 'B' | 'C';
  profile: string;
  task_id: string;
  transfer_task_id: string | null;
  domain: 'coding' | 'science';
  op: string;
  op_cap: number;
  difficulty: number;
  prompt: string;
  obs_before: number[];
  obs_after: number[];
  state_labels: string[];
  valid_actions: number[];
  masked_reasons: Record<string, string>;
  selected_action: number;
  route: 'HUMAN_FIRST' | 'AI_FIRST';
  requested_level: number;
  capped_level: number;
  actual_level: number;
  was_capped: boolean;
  policy_inspector: PolicyInspectorData;
  hint: HintItem;
  attempt: {
    independent_attempt: boolean;
    independent_success: boolean;
    assistance_used: boolean;
    attempts_made: number;
    immediate_success: boolean;
    time_sec: number;
    frustrated: boolean;
    abandoned: boolean;
    copied: boolean;
    prob_stage1_unaided: number | null;
    assistance_effect: number;
    difficulty_penalty: number;
    prob_assisted: number;
  };
  knowledge_before: KnowledgeSnapshot;
  knowledge_after: KnowledgeSnapshot;
  reward: {
    progress_term: number;
    takeover_term: number;
    full_assist_term: number;
    transfer_term: number;
    op_penalty: number;
    step_reward: number;
    cumulative_reward: number;
  };
  transfer: {
    pre_transfer: number;
    current_transfer_est: number;
    transfer_gain_pp: number;
    repeats: number;
    transfer_prob_formula: number;
  };
  researcher_private_state: {
    initial_mastery: number;
    mastery_before: number;
    current_mastery: number;
    dependence: number;
    transfer_damage_before: number;
    transfer_damage: number;
    frustration_count: number;
    copy_count: number;
    abandoned_count: number;
    help_seeking_count: number;
  };
}

export interface FamilyTrace {
  family: 'A' | 'B' | 'C';
  profile: string;
  policy: string;
  freeze_policy: boolean;
  train_episodes: number;
  seed: number;
  summary: {
    pre_transfer: number;
    post_transfer: number;
    transfer_gain_pp: number;
    immediate_success_rate: number;
    first_attempt_rate: number;
    assist_spent: number;
    cumulative_reward: number;
    final_mastery: number;
    final_transfer_damage: number;
    copy_count: number;
    frustration_count: number;
    abandoned_count: number;
  };
  events: StepEvent[];
}

export interface StudioSimulateResponse {
  execution_mode: string;
  mode: string;
  seed: number;
  transfer_repeats: number;
  tasks: {
    step: number;
    task_id: string;
    transfer_task_id: string | null;
    domain: 'coding' | 'science';
    difficulty: number;
    operations: string[];
    prompt: string;
  }[];
  families: Record<'A' | 'B' | 'C', FamilyTrace>;
}

export interface LlmInspectResponse {
  execution_mode: string;
  live_llm_available: boolean;
  model: string;
  model_revision: string;
  prompt_version: string;
  batch_size: number;
  shards: number;
  thinking_enabled: boolean;
  task: {
    task_id: string;
    domain: 'coding' | 'science';
    difficulty: number;
    prompt: string;
    available_ops: string[];
    selected_op: string;
    op_cap: number;
    op_focus: string;
    science_no_leak: string | null;
    science_l2_abstract_stripped: boolean;
    gold: any;
    reference_solution: string | null;
  };
  selected_level: number;
  is_handwritten: boolean;
  attempts_trace: {
    attempt: number;
    temperature: number;
    top_p: number;
    max_new_tokens: number;
    cache_key: string;
    recorded_in_cache: boolean;
    system_prompt: string;
    user_prompt: string;
    retry_feedback: string;
    raw_text: string | null;
    cleaned_text: string | null;
    validator: {
      leakage_flag: boolean;
      compliance_flag: boolean;
      reasons: string[];
      leak_why: string[];
      word_count?: number;
      compliance_checks?: { check: string; passed: boolean; detail: string }[];
      leakage_checks?: { check: string; passed: boolean; detail: string }[];
    } | null;
    accepted?: boolean;
  }[];
  fallback_example: string | null;
  final_hint: HintItem;
  ladder: HintItem[];
  pipeline_stages?: {
    id: string;
    index: number;
    label: string;
    status: string;
    summary: string;
    input_data: any;
    output_data: any;
    algorithm: string;
    source_function: string;
    next_stage_data: any;
  }[];
}

export interface SuggestedTaskItem {
  task_id: string;
  domain: 'coding' | 'science';
  difficulty: number;
  operations: string[];
  prompt_preview: string;
  score: number;
}

export interface RoleplayMessage {
  role: 'student' | 'system' | 'assistant';
  title: string;
  text: string;
}

export interface RoleplayState {
  roleplay_id: string;
  question_text: string;
  task_id: string;
  domain: 'coding' | 'science';
  operation: string;
  op_cap: number;
  difficulty: number;
  route: 'HUMAN_FIRST' | 'AI_FIRST';
  current_level: number;
  completed: boolean;
  solved: boolean;
  at_op_cap: boolean;
  current_hint: HintItem;
  observable_knowledge: {
    domain_k: number;
    op_k: number;
    coding_k: number;
    science_k: number;
  };
  simulated_state: {
    mastery_pct: number;
    transfer_damage_pct: number;
    attempts: number;
  };
  messages: RoleplayMessage[];
  grading_disclaimer: string;
}

export interface QuestionSubmitResponse {
  question_mode: 'MODE_A_DATASET_REPLAY' | 'MODE_B_CUSTOM_QUESTION';
  execution_mode: string;
  live_llm_available: boolean;
  question_text: string;
  match_reason: string;
  confidence: number;
  matched_task?: {
    task_id: string;
    domain: 'coding' | 'science';
    difficulty: number;
    operations: string[];
    transfer_task_id: string | null;
    prompt: string;
  };
  domain: 'coding' | 'science';
  operation: string;
  op_cap: number;
  difficulty: number;
  suggested_tasks: SuggestedTaskItem[];
  notice?: string;
  ladder: HintItem[];
  simulation: StudioSimulateResponse | null;
  roleplay: RoleplayState | null;
}

export interface ColabReplayBundle {
  experiment_id: string;
  model: string;
  model_revision: string;
  prompt_version: string;
  colab_generation: {
    batch_size: number;
    shards: { shard: string; records: number; violations: number; recovered: number; fallback: number }[];
    stats: Record<string, any>;
    final_sources: { qwen: number; handwritten: number; fallback: number; missing_cache: number };
  };
  dataset_pipeline: {
    raw_corpus: Record<string, number>;
    prepared_summary: Record<string, any>;
  };
  lora_architecture: {
    config: Record<string, any>;
    training_config: Record<string, any>;
    train_metrics: Record<string, any>;
    best_checkpoint_step: number;
    best_eval_loss: number;
    eval_curve: { step: number; eval_loss: number; epoch: number }[];
    train_curve: { step: number; loss: number; lr: number }[];
  };
  paired_evaluation: Record<string, any>;
  paired_samples: any[];
  independent_evaluation: Record<string, any>;
  cross_family_benchmark: {
    protocol: string;
    rows: { heldout_family: string; training_families: string; rl: number; rule_adaptive: number; always_none: number; fixed_human_first: number }[];
  };
  smoke_fixture_reference: {
    seed: number;
    profile: string;
    transfer_repeats: number;
    tasks: string[];
    pre_transfer: number;
    expected: Record<string, Record<string, number>>;
  };
}

export interface DemoLevelInfo {
  step: number;
  level: number;
  name: string;
  short: string;
  desc: string;
}

export interface DemoAttemptEntry {
  attempt_no: number;
  level: number;
  step_of_5: number;
  level_name: string;
  response_type: StudentResponseType;
  success: boolean;
  frustration_after: number;
  mastery_after: number;
}

export interface DemoState {
  question_number: number;
  total_questions: number;
  task: {
    id: string;
    domain: 'coding' | 'science';
    op: string;
    op_cap: number;
    difficulty: number;
    prompt: string;
    code_snippet: string | null;
  };
  route: 'HUMAN_FIRST' | 'AI_FIRST';
  current_level: number;
  current_step_of_5: number;
  level_info: DemoLevelInfo;
  all_levels: DemoLevelInfo[];
  hint: HintItem;
  completed: boolean;
  solved: boolean;
  reached_max_level: boolean;
  can_advance: boolean;
  attempts: DemoAttemptEntry[];
  state: {
    mastery: number;
    frustration: number;
    transfer_damage: number;
    pre_transfer: number;
    post_transfer_est: number;
    transfer_gain_est: number;
    abandoned: boolean;
    copied: boolean;
  };
}

export interface SimStartResponse {
  session_id: string;
  family: 'A' | 'B' | 'C';
  profile: string;
  policy: string;
  domain: 'coding' | 'science' | 'mixed';
  seed: number;
  total_steps: number;
  pre_transfer: number;
  initial_mastery: number;
  initial_obs: number[];
  demo_state?: DemoState;
}

export interface SimStepResponse {
  step: number;
  total_steps: number;
  done: boolean;
  task: {
    id: string;
    domain: 'coding' | 'science';
    op: string;
    op_cap: number;
    difficulty: number;
    prompt: string;
    code_snippet: string | null;
  };
  routing: {
    route: 'HUMAN_FIRST' | 'AI_FIRST';
    requested_level: number;
    capped_level: number;
    actual_level: number;
  };
  hint: HintItem;
  state: {
    mastery: number;
    frustration: number;
    transfer_damage: number;
    pre_transfer: number;
    post_transfer_est: number;
    transfer_gain_est: number;
    immediate_success: boolean;
    reward: number;
    cumulative_reward: number;
    abandoned: boolean;
    copied: boolean;
  };
}

export interface SimCompareResponse {
  active: SimStepResponse;
  ai_first_full: SimStepResponse;
}

export interface BenchmarkRow {
  experiment: string;
  label: string;
  category: string;
  n_seeds: number;
  immediate_success: number | null;
  immediate_success_ci95: number | null;
  post_transfer: number | null;
  post_transfer_ci95: number | null;
  transfer_gain: number | null;
  transfer_gain_ci95: number | null;
  assist_spent: number | null;
  assist_spent_ci95: number | null;
  full_assist_rate: number | null;
  full_assist_rate_ci95: number | null;
  first_attempt_rate: number | null;
  first_attempt_rate_ci95: number | null;
  takeover_rate: number | null;
  takeover_rate_ci95: number | null;
  efficiency: number | null;
  efficiency_ci95: number | null;
}

export interface BenchmarksResponse {
  benchmark_name: string;
  policies: BenchmarkRow[];
  ablations: BenchmarkRow[];
  cross_family: Record<string, any>[];
  cross_family_matrix: ColabReplayBundle['cross_family_benchmark'];
  lora_evaluation: Record<string, any>;
  independent_gold_hidden: Record<string, any>;
  smoke_fixture_reference: ColabReplayBundle['smoke_fixture_reference'];
  hint_generation?: ColabReplayBundle['colab_generation'];
  lora_architecture?: ColabReplayBundle['lora_architecture'];
  dataset_pipeline?: ColabReplayBundle['dataset_pipeline'];
  extended?: {
    generalization_v1: { summary: Record<string, any>[]; paired_comparisons: Record<string, any>[] };
    cross_family_detailed: Record<string, any>[];
    robustness_stress_test: Record<string, any>[];
    experiment_logs: Record<string, any>[];
  };
}

export interface TutorScenario {
  id: string;
  title: string;
  category: string;
  provenance: 'colab_replay' | 'behavioral_demo';
  description: string;
  family: 'A' | 'B' | 'C';
  profile: string;
  policy: string;
  mode: 'roleplay' | 'auto' | 'replay';
  seed: number;
  task_id: string;
  operation: string;
  replay_level?: number;
  session_length?: number;
  compare_families?: boolean;
}

export interface TutorMessage {
  id: string;
  event_id: string;
  role: 'student' | 'assistant' | 'system';
  title: string;
  text: string;
  meta?: Record<string, any>;
}

export interface TutorLadderPill {
  level: number;
  label: string;
  locked: boolean;
  active: boolean;
  completed: boolean;
}

export interface TutorAssistanceOption {
  level: number;
  button_label: string;
  short: string;
  enabled: boolean;
  locked: boolean;
  recommended: boolean;
  lock_reason: string | null;
}

export interface TutorSnapshot {
  event_id: string;
  neutral?: boolean;
  task_index: number;
  total_tasks: number;
  task_id: string | null;
  domain: 'coding' | 'science' | null;
  operation: string | null;
  difficulty: number | null;
  decision: {
    policy: string;
    is_recorded_benchmark_policy: boolean;
    route: 'HUMAN_FIRST' | 'AI_FIRST';
    policy_recommended_route?: 'HUMAN_FIRST' | 'AI_FIRST';
    policy_recommended_level?: number;
    user_requested_level?: number | null;
    action_id: number;
    requested_level: number;
    capped_level: number;
    actual_level: number | null;
    op_cap: number;
    obs_before: number[];
    obs_after: number[];
    state_labels: string[];
    valid_actions: number[];
    masked_reasons: Record<string, string>;
    policy_inspector: PolicyInspectorData;
    attempt: any;
  } | null;
  knowledge: {
    before: KnowledgeSnapshot;
    after: KnowledgeSnapshot;
    coding_before: number;
    coding_after: number;
    science_before: number;
    science_after: number;
    level_weight_used: number | null;
    researcher_private: {
      mastery_before_pct: number;
      mastery_after_pct: number;
      dependence_pct: number;
      transfer_damage_before_pct: number;
      transfer_damage_after_pct: number;
    };
  };
  hint_pipeline: Record<string, any> | null;
  reward: {
    progress_term: number;
    takeover_term: number;
    full_assist_term: number;
    transfer_term: number;
    step_reward: number;
    cumulative_reward: number;
  } | null;
  transfer: {
    pre_transfer: number;
    post_transfer: number | null;
    transfer_gain_pp: number;
  };
}

export interface TutorSessionState {
  session_id: string;
  state: string;
  mode: 'roleplay' | 'auto' | 'replay';
  family: 'A' | 'B' | 'C';
  profile: string;
  policy: string;
  is_recorded_benchmark_policy: boolean;
  seed: number;
  task_index: number;
  total_tasks: number;
  current_task: {
    task_id: string;
    domain: 'coding' | 'science';
    operation: string;
    op_cap: number;
    difficulty: number;
  } | null;
  waiting_for_student_answer: boolean;
  composer_prompt: string;
  next_step_label: string;
  next_step_disabled: boolean;
  ladder_status: TutorLadderPill[];
  knowledge_summary: { coding: number; science: number };
  pre_transfer: number;
  post_transfer: number | null;
  cumulative_reward: number;
  assist_spent: number;
  messages: TutorMessage[];
  snapshots: Record<string, TutorSnapshot>;
  active_event_id: string;
  post_task_archive: HintItem[] | null;
  family_comparison?: Record<'A' | 'B' | 'C', any>;
}
