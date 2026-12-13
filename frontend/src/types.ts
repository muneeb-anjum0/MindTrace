export interface Page<T> {
  items: T[];
  total: number;
  offset: number;
  limit: number;
}
export interface Model {
  id: string;
  filename: string;
  file_size: number;
  architecture: string | null;
  quantization: string | null;
  parameter_count: string | null;
  context_length: number | null;
  chat_template_available: boolean;
  compatibility: string;
  fingerprint: string;
}
export interface Dataset {
  dataset_id: string;
  version: string;
  fingerprint: string;
  case_count: number;
  categories: string[];
  source: string;
}
export interface Case {
  case_id: string;
  category: string;
  prompt: string;
  expected_answer: string | null;
  accepted_answers: string[];
  evaluator: string;
  provenance: string;
  supported_mutations: string[];
  evidence: string | null;
}
export interface DatasetDetail extends Dataset {
  cases: Case[];
}
export interface Experiment {
  experiment_id: string;
  name: string;
  state: string;
  planned_tasks: number;
  task_states: Record<string, number>;
  progress: number;
  created_at: string;
  started_at: string | null;
  completed_at: string | null;
  deleted_at?: string | null;
  parallel_limit?: number | null;
  scheduling_reason?: string | null;
}
export interface Task {
  task_id: string;
  ordinal: number;
  model_id: string;
  case_id: string;
  category: string;
  strategy: string;
  repetition: number;
  seed: number;
  state: string;
  outcome: string | null;
  original_prompt: string;
  executed_prompt: string;
  expected_answer: string | null;
  response: string | null;
  extracted_answer: string | null;
  accepted_answers: string[];
  evidence: string[];
  details: Record<string, unknown>;
  error_message: string | null;
  duration_seconds: number | null;
  throughput_tokens_per_second: number | null;
}
export interface System {
  version: string;
  database: string;
  runtime_available: boolean;
  runtime_version: string | null;
  worker_active: boolean;
  worker_heartbeat_at: string | null;
  cpu: string | null;
  gpu: string | null;
  gpu_memory: string | null;
  gpu_driver: string | null;
}
export interface Specification {
  spec_version: 1;
  name: string;
  dataset_id: string;
  dataset_version: string;
  case_ids: string[];
  model_ids: string[];
  seed: number;
  repetitions: number;
  mutations: { strategy: string; parameters: Record<string, string> }[];
  generation_configs: {
    max_tokens: number;
    temperature: number;
    top_p: number;
  }[];
  context_size: number;
  max_inference_count: number;
}
export interface PlanRequest {
  specification: Specification;
  approve_over_budget: boolean;
}
export interface Plan {
  planned_inference_count: number;
  dataset_case_count: number;
  estimated_runtime_seconds: number | null;
  over_budget: boolean;
  over_budget_approved: boolean;
  mutation_skips: { case_id: string; strategy: string; reason: string }[];
}
export interface Submission {
  experiment_id: string;
  state: string;
  created: boolean;
}
export interface Metric {
  planned: number;
  evaluated: number;
  completed: number;
  correct: number;
  incorrect: number;
  ambiguous: number;
  unparseable: number;
  unsupported: number;
  errors: number;
  accuracy: number | null;
  coverage: number | null;
  accuracy_ci_lower: number | null;
  accuracy_ci_upper: number | null;
  meaning_preserving: boolean;
}
export interface Comparison {
  model_a: string;
  model_b: string;
  category: string;
  strategy: string;
  matched_cases: number;
  matched_pairs: number;
  model_a_accuracy: number | null;
  model_b_accuracy: number | null;
  accuracy_delta: number | null;
  holm_adjusted_p_value: number | null;
}
export interface Analysis {
  confidence_level: number;
  interval_method: string;
  independent_unit: string;
  groups: Record<string, Metric>;
  model_comparisons: Comparison[];
  paired_comparisons: unknown[];
}
