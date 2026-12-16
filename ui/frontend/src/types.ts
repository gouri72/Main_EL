export type TabId = 'overview' | 'sim' | 'benchmarks';
export type DomainFilter = 'coding' | 'science' | 'mixed';
export type StudentResponseType = 'clueless' | 'fully_wrong' | 'partially_correct' | 'full_correct';

export interface TaskDetail {
  id: string;
  domain: 'coding' | 'science';
  op: string;
  op_cap: number;
  op_penalty: number;
  difficulty: number;
  prompt: string;
  code_snippet: string | null;
  error_types: string[];
  transfer_task_id: string | null;
}

export interface PromptState {
  step: number;
  total_steps: number;
  task: TaskDetail;
  recommended: {
    action_id: number;
    route: 'HUMAN_FIRST' | 'AI_FIRST';
    requested_level: number;
    capped_level: number;
    was_capped: boolean;
  };
  preloaded_hint: HintItem | null;
  hint_ladder: HintItem[];
}

export interface HintItem {
  fetched: boolean;
  task_id: string;
  op: string;
  level: number;
  source: string;
  text: string;
  compliant: boolean;
  compliance_flag: boolean;
  leakage_flag: boolean;
  reasons: string[];
  leak_why: string[];
  cached_latency_ms: number;
  locked?: boolean;
}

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
  description: string;
}

export interface OperationConfig {
  id: string;
  cap: number;
  penalty: number;
}

export interface AppConfig {
  families: FamilyConfig[];
  profiles: ProfileConfig[];
  policies: PolicyConfig[];
  operations: OperationConfig[];
  hint_bank_stats: {
    total?: number;
    first_pass_violations?: number;
    regenerated_ok?: number;
    fallback?: number;
    handwritten?: number;
    model?: string;
    prompt_version?: string;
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
  current_prompt_state: PromptState | null;
  demo_state?: DemoState;
  tasks_preview: {
    step: number;
    task_id: string;
    domain: 'coding' | 'science';
    difficulty: number;
    op: string;
    op_cap: number;
  }[];
}

export interface SimStepResponse {
  session_id: string;
  step: number;
  total_steps: number;
  done: boolean;
  task: {
    id: string;
    domain: 'coding' | 'science';
    op: string;
    op_cap: number;
    op_penalty: number;
    difficulty: number;
    prompt: string;
    code_snippet: string | null;
    error_types: string[];
    transfer_task_id: string | null;
  };
  routing: {
    action_id: number;
    policy_recommended_action?: number;
    route: 'HUMAN_FIRST' | 'AI_FIRST';
    requested_level: number;
    capped_level: number;
    actual_level: number;
    was_capped: boolean;
    allowed_levels: number[];
  };
  stage_1_unaided: {
    attempted: boolean;
    success: boolean;
    hesitation_flag: boolean;
    response_type?: StudentResponseType | null;
  };
  stage_2_response_type?: StudentResponseType | null;
  hint: HintItem;
  hint_ladder?: HintItem[];
  state: {
    mastery: number;
    est_domain_knowledge: number;
    est_op_knowledge: number;
    knowledge_bins: {
      domain_knowledge_bin: number;
      operation_knowledge_bin: number;
    };
    transfer_damage: number;
    frustration: number;
    frustration_flag: boolean;
    frustration_count: number;
    reward: number;
    cumulative_reward: number;
    pre_transfer: number;
    post_transfer_est: number;
    transfer_gain_est: number;
    immediate_success: boolean;
    attempts_made: number;
    time_sec: number;
    abandoned: boolean;
    copied: boolean;
    obs_before: number[];
    obs_after: number[];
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

export interface SimCompareResponse {
  session_id: string;
  step: number;
  active_policy: string;
  active_outcome: SimStepResponse;
  human_first: SimStepResponse;
  ai_first_full: SimStepResponse;
  delta: {
    transfer_gain_pp: number;
    transfer_damage_pp: number;
    reward_diff: number;
  };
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

export interface InteractiveAttemptResponse {
  stage_phase: 'awaiting_stage2' | 'completed';
  step?: number;
  total_steps?: number;
  task?: TaskDetail;
  routing?: SimStepResponse['routing'];
  stage_1_unaided?: SimStepResponse['stage_1_unaided'];
  hint?: HintItem;
  hint_ladder?: HintItem[];
  state_preview?: {
    mastery: number;
    frustration: number;
    frustration_flag: boolean;
    transfer_damage: number;
    pre_transfer: number;
  };
  step_result?: SimStepResponse;
  next_prompt_state?: PromptState | null;
}

export interface BenchmarksResponse {
  benchmark_name: string;
  policies: BenchmarkRow[];
  ablations: BenchmarkRow[];
  cross_family: Record<string, any>[];
  lora_evaluation: Record<string, any>;
  independent_gold_hidden: Record<string, any>;
  hint_bank_stats: Record<string, any>;
}
