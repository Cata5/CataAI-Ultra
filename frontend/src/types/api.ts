/**
 * Type definitions for the NeuralFoundry workstation UI.
 * Matches backend contracts in src/dashboard/server.py and worker protocols.
 */

export type RunState =
  | "IDLE"
  | "STARTING"
  | "RUNNING"
  | "PAUSED"
  | "STOPPING"
  | "STOPPED"
  | "COMPLETED"
  | "FAILED";

export interface MetricPoint {
  step: number;
  loss: number;
  train_loss?: number;
  val_loss?: number | null;
  latest_val_loss?: number | null;
  latest_val_step?: number | null;
  latest_val_timestamp?: number | null;
  val_status?: "completed" | "awaiting" | "evaluating";
  eval_interval?: number;
  last_val_step?: number | null;
  next_val_step?: number | null;
  learning_rate: number;
  muon_lr?: number;
  adamw_lr?: number;
  base_muon_lr?: number;
  base_adamw_lr?: number;
  sched_phase?: "warmup" | "stable" | "decay";
  sched_factor?: number;
  lr_multiplier?: number;
  adaptive_lr_factor?: number;
  tokens_seen?: number;
  tokens?: number;
  tokens_per_second?: number;
  tokens_per_sec?: number;
  tokens_in_epoch?: number;
  tokens_per_epoch?: number;
  current_epoch?: number;
  target_epochs?: number | null;
  duration_mode?: "steps" | "epochs";
  epoch_pct?: number;
  step_time_ms?: number;
  active_training_time_s?: number;
  grad_norm?: number | null;
  memory_allocated_mb?: number | null;
  vram_used_gb?: number;
  phase?: string | null;
  timestamp?: number;
  created_at?: string;
  [key: string]: any;
}

export interface SystemStatus {
  state: RunState;
  run_id: string | null;
  active_network?: string;
  active_workspace?: string;
  latest_metrics: MetricPoint | null;
  alerts_count: number;
  last_run?: RunItem | null;
  timestamp: number;
}

export interface HardwareTelemetry {
  gpu_name?: string;
  device_name?: string;
  gpu_count?: number;
  cuda_available: boolean;
  backend_type?: string;
  compute_capability?: string;
  system_ram_total_mb?: number;
  system_ram_free_mb?: number;
  supported_precisions?: string[];
  hardware_profile?: {
    mode: string;
    device_type: string;
    total_memory_mb: number;
    total_memory_gb: number;
    max_memory_allocated_mb: number;
    max_memory_allocated_gb: number;
    usable_ratio: number;
    warning_threshold_mb: number;
    critical_threshold_mb: number;
    emergency_threshold_mb: number;
    recommended_micro_batch: number;
    enable_grad_checkpointing: boolean;
    supported_precisions: string[];
    active_precision: string;
  };
  resource_profiles?: Record<string, any>;
  gpu_utilization_pct?: number;
  gpu_util_percent?: number;
  memory_used_mb?: number;
  used_vram_mb?: number;
  memory_total_mb?: number;
  total_vram_mb?: number;
  memory_free_mb?: number;
  free_vram_mb?: number;
  memory_utilization_pct?: number;
  vram_percent?: number;
  temperature_c: number;
  power_draw_w?: number;
  power_draw_watts?: number;
  power_limit_w?: number;
  power_limit_watts?: number;
  core_clock_mhz?: number;
  sm_clock_mhz?: number;
  memory_clock_mhz?: number;
  mem_clock_mhz?: number;
  system_ram_used_mb?: number;
  system_ram_used_gb?: number;
  system_ram_total_gb?: number;
  pytorch_allocated_mb?: number;
  pytorch_reserved_mb?: number;
  throttle_reasons?: string[];
  timestamp: number;
  is_available?: boolean;
  torch_version?: string;
  cuda_version?: string | null;
  cpu_threads?: number;
  flash_attention_available?: boolean;
  liger_kernel_available?: boolean;
  muon_available?: boolean;
}

export interface WorkspaceItem {
  id: string;
  name: string;
  description: string;
  root_path: string;
  is_active: boolean;
  config: Record<string, any>;
  run_count?: number;
  checkpoint_count?: number;
  dataset_count?: number;
  created_at: number;
  updated_at: number;
}

export interface PluginItem {
  id: string;
  name: string;
  version: string;
  description: string;
  category: string;
  author: string;
  enabled: boolean;
  is_valid: boolean;
  validation_error?: string | null;
  supported_features?: string[];
  config_schema?: Record<string, any>;
}

export interface Alert {
  id: number;
  run_id?: string;
  step?: number;
  level: "INFO" | "WARNING" | "CRITICAL" | "ERROR";
  category: string;
  message: string;
  created_at?: string;
  timestamp?: number;
}

export interface RunItem {
  id: string;
  name: string;
  status: RunState;
  config: Record<string, any>;
  started_at: string;
  created_at?: string;
  completed_at?: string | null;
  total_steps: number;
  total_tokens: number;
  best_val_loss?: number | null;
  final_loss?: number | null;
  error_message?: string | null;
  workspace_id?: string;
}

export interface CheckpointItem {
  id: string;
  filename: string;
  run_id?: string;
  step: number;
  val_loss?: number | null;
  size_mb: number;
  created_at?: string;
  path: string;
  is_best?: boolean;
  is_saved_model?: boolean;
  model_name?: string;
}

export interface DatasetItem {
  id: string;
  name: string;
  source: string;
  status: string;
  size_mb: number;
  total_tokens?: number;
  train_tokens?: number;
  val_tokens?: number;
  stats?: Record<string, any>;
  created_at?: string;
  is_uploaded?: boolean;
  file_path?: string;
  file_size_bytes?: number;
  size_bytes?: number;
  available?: boolean;
  file_exists?: boolean;
  token_cache_exists?: boolean;
  missing_reason?: string | null;
}

export interface DatasetOperationStatus {
  job_id: string;
  kind: "tokenize" | "clean" | "quality" | string;
  dataset_id?: string | null;
  dataset_name?: string | null;
  status: "queued" | "running" | "completed" | "failed" | "unknown" | string;
  phase?: string;
  message?: string;
  current?: number;
  total?: number | null;
  percent?: number | null;
  result?: any;
  error?: string;
  updated_at?: string;
}

export interface RuntimeStatus {
  ready: boolean;
  python_found?: boolean;
  torch_ready?: boolean;
  version?: string;
  python: string;
  manifest: string | null;
  data_dir: string;
  message: string;
}

export interface StorageInfo {
  data_dir: string;
  install_dir: string;
  checkpoints_dir: string;
  default_checkpoints_dir: string;
  models_dir: string;
  logs_dir: string;
  portable: boolean;
  checkpoints_writable?: boolean;
  data_writable?: boolean;
}

export interface SFTFormatResult {
  success: boolean;
  input_path: string;
  output_path: string;
  format: string;
  valid_records: number;
  invalid_records: number;
  total_records: number;
  token_count?: number | null;
  sha256: string;
  errors: { line: number; error: string }[];
  dataset?: any;
}

export interface NetworkConfig {
  id: string;
  name: string;
  description?: string;
  task_type?: string;
  architecture_type?: string;
  architecture_family?: string;
  layers?: any[];
  layers_config?: any[];
  nodes?: any[];
  edges?: any[];
  vocab_size?: number;
  d_model?: number;
  n_layers?: number;
  n_q?: number;
  n_kv?: number;
  d_ff?: number;
  kernel_size?: number;
  total_params?: number;
  total_parameters?: number;
  parameters?: {
    total_params: number;
    trainable_params: number;
    non_trainable_params?: number;
    breakdown?: Record<string, number>;
  };
  memory?: {
    model_weights_mb: number;
    optimizer_states_mb: number;
    gradients_mb: number;
    activations_mb: number;
    total_training_vram_mb: number;
    fits_6gb_gpu: boolean;
  };
}

export type ComponentLevel = "layer" | "module" | "architecture";

export interface ComponentConfigField {
  key: string;
  label: string;
  type: "int" | "float" | "bool" | "str";
  default: any;
  min?: number;
  max?: number;
  step?: number;
  options?: string[];
  description: string;
  unit?: string;
}

export interface ComponentChild {
  component_id: string;
  role: string;
}

export interface NetworkComponent {
  id: string;
  name: string;
  level: ComponentLevel;
  level_label: string;
  category: string;
  icon: string;
  description: string;
  input_contract: string;
  output_contract: string;
  default_config: Record<string, any>;
  config_schema: ComponentConfigField[];
  validation: string[];
  parameter_formula: string;
  pytorch_reference: string;
  factory: string;
  children: ComponentChild[];
  expandable: boolean;
  has_parameters: boolean;
  serialization: Record<string, any>;
  training: boolean;
  inference: boolean;
  dtypes: string[];
  devices: string[];
  dependencies: string[];
  optional_dependencies: string[];
  tags: string[];
  notes: string;
  internal_options: Record<string, string>;
  legacy_layer_types: string[];
  available: boolean;
  /** True when this component can run inside a composed block as a stage. */
  stage_composable?: boolean;
}

export interface NetworkComponentCategory {
  id: string;
  name: string;
  icon: string;
  description: string;
  order: number;
  count: number;
  level_counts: Record<ComponentLevel, number>;
}

export interface NetworkComponentCatalog {
  version: string;
  categories: NetworkComponentCategory[];
  components: NetworkComponent[];
  levels: { id: ComponentLevel; label: string }[];
  optional_dependencies: Record<string, boolean>;
  unavailable: { id: string; name: string; reason: string; dependency: string | null }[];
  legacy_layer_types: Record<string, string>;
  counts: Record<"total" | ComponentLevel, number>;
}

export interface NetworkComponentPreview {
  component_id: string;
  valid: boolean;
  errors: string[];
  normalized_config?: Record<string, any>;
  parameter_count: number;
  parameter_breakdown: Record<string, number>;
  input_contract?: string;
  output_contract?: string;
  children?: ComponentChild[];
  pytorch_reference?: string;
}

export interface PipelinePhase {
  name: string;
  phase_type: string;
  enabled?: boolean;
  dataset_source: string;
  dataset_name?: string;
  network_id?: string;
  network_name?: string;
  task_family?: string;
  target_tokens?: number;
  target_steps: number;
  micro_batch_size?: number;
  grad_accum_steps?: number;
  seq_len?: number;
  learning_rate: number;
  warmup_steps?: number;
  eval_frequency?: number;
  checkpoint_frequency?: number;
  pause_after_completion?: boolean;
  run_payload?: Record<string, any>;
}

export interface PipelineItem {
  id: string;
  name: string;
  status: string;
  current_phase_index: number;
  current_phase_idx?: number;
  phases: PipelinePhase[];
  state?: {
    last_checkpoint?: string | null;
    history?: Array<{
      phase_index: number;
      phase_name: string;
      completed_step: number;
      checkpoint?: string;
    }>;
  };
}

export interface BenchmarkResult {
  id: number;
  run_id?: string;
  checkpoint_id?: string;
  task_name: string;
  score: number;
  metric_name: string;
  details?: Record<string, any>;
  created_at: string | number;
}

export interface SystemLogEntry {
  id: number;
  timestamp: string;
  level: "ERROR" | "WARN" | "INFO" | "DEBUG";
  source: "WORKER" | "BACKEND" | "TAURI" | "SYSTEM" | "DATABASE";
  message: string;
  raw: string;
}


// -------------------- Training Playbook: Lessons Learned --------------------

export type LessonStatus = "draft" | "published" | "archived";
export type LessonOutcome = "success" | "failure" | "mixed" | "unknown";
export type LessonEvidenceLevel =
  | "personal_observation"
  | "repeated_pattern"
  | "experimentally_validated"
  | "best_practice";

export interface LessonSetup {
  experiment_name?: string;
  dataset_name?: string;
  dataset_size?: string;
  model_name?: string;
  parameter_count?: string;
  batch_size?: string;
  grad_accumulation?: string;
  effective_batch_size?: string;
  learning_rate?: string;
  optimizer?: string;
  scheduler?: string;
  weight_decay?: string;
  grad_clip?: string;
  sequence_length?: string;
  precision?: string;
  hardware?: string;
  notes?: string;
}

export interface LessonMetricEvidence {
  label: string;
  value: string;
  step?: number | null;
}

export interface LessonObservations {
  expected?: string;
  actual?: string;
  symptoms?: string[];
  suspected_cause?: string;
  metric_evidence?: LessonMetricEvidence[];
}

export interface LessonSolution {
  changes?: string;
  experiment_result?: string;
  worked?: "yes" | "no" | "partly" | "unknown";
  alternative?: string;
}

export interface LessonRecommendation {
  id?: string;
  text: string;
  evidence_level: LessonEvidenceLevel;
  issue_tags?: string[];
}

export interface LessonAttempt {
  id?: string;
  label: string;
  run_id?: string | null;
  outcome: LessonOutcome;
  illustrative?: boolean;
  setup?: Record<string, string>;
  observations?: string;
  metrics_summary?: Record<string, number> | null;
  run_available?: boolean;
  current_run_status?: string | null;
}

export interface LessonAutoContext {
  run_id?: string;
  run_available?: boolean;
  run_name?: string;
  status?: string;
  error_message?: string | null;
  captured_at?: number;
  config?: Record<string, any>;
  dataset?: {
    id?: string;
    name?: string;
    format?: string;
    token_count?: number;
    sample_count?: number;
    revision?: string;
    file_available?: boolean;
  } | null;
  metrics_summary?: Record<string, any> | null;
  series?: Record<string, Array<{ step: number; value: number }>>;
  alerts?: Array<{ level?: string; message?: string; created_at?: number }>;
  log_excerpt?: string[];
  signals?: Array<{ key: string; label: string; detail: string; severity?: string }>;
  limitations?: string[];
}

export interface LessonDocument {
  schema_version?: number;
  setup?: LessonSetup;
  observations?: LessonObservations;
  solution?: LessonSolution;
  takeaway?: string;
  recommendations?: LessonRecommendation[];
  attempts?: LessonAttempt[];
  auto_context?: LessonAutoContext | null;
  field_sources?: { setup?: string; observations?: string; solution?: string };
  example_note?: string;
  copied_from?: { id: string; title: string; is_example?: boolean };
  adapted_from_example?: boolean;
}

export interface LessonSummary {
  id: string;
  title: string;
  description?: string;
  category: string;
  status: LessonStatus;
  outcome: LessonOutcome;
  model_name?: string | null;
  architecture?: string | null;
  parameter_count?: number | null;
  lesson_date?: string | null;
  source_kind: "manual" | "run" | "example";
  source_run_id?: string | null;
  tags: string[];
  issue_tags: string[];
  is_example: boolean;
  created_at?: number | string;
  updated_at?: number | string;
  archived_at?: number | string | null;
  takeaway?: string;
  setup?: LessonSetup;
  symptoms?: string[];
  recommendation_count?: number;
  attempt_count?: number;
  relation?: string;
}

export interface LessonRelated extends LessonSummary {
  relation?: string;
}

export interface LessonRecord extends LessonSummary {
  document: LessonDocument;
  source_run_available?: boolean;
  source_run?: {
    id: string;
    name?: string;
    status?: string;
    error_message?: string | null;
    updated_at?: number | string;
    dataset_source?: string;
  } | null;
  related?: LessonRelated[];
  revision_count?: number;
  latest_revision?: number;
}

export interface LessonStats {
  documented_experiments: number;
  successful_experiments: number;
  failed_experiments: number;
  lessons_created: number;
  published: number;
  drafts: number;
  archived: number;
  examples: number;
  top_problems: Array<{ issue: string; count: number }>;
  by_category: Array<{ category: string; count: number }>;
  recent: LessonSummary[];
}

export interface LessonFacetValue {
  value: string;
  count: number;
}

export interface LessonFacets {
  categories: LessonFacetValue[];
  outcomes: LessonFacetValue[];
  models: LessonFacetValue[];
  architectures: LessonFacetValue[];
  issues: LessonFacetValue[];
  tags: LessonFacetValue[];
}

export interface LessonFilters {
  q?: string;
  category?: string;
  outcome?: string;
  model?: string;
  architecture?: string;
  issue?: string;
  tag?: string;
  status?: LessonStatus | "";
  include_examples?: boolean;
  examples_only?: boolean;
  include_archived?: boolean;
  limit?: number;
  offset?: number;
}

export interface LessonListResponse {
  lessons: LessonSummary[];
  total: number;
  stats: LessonStats;
  facets: LessonFacets;
}

export interface LessonSourceResponse {
  draft: {
    title?: string;
    description?: string;
    category?: string;
    status?: LessonStatus;
    outcome?: LessonOutcome;
    source_kind?: string;
    source_run_id?: string | null;
    model_name?: string | null;
    architecture?: string | null;
    parameter_count?: number | null;
    tags?: string[];
    issue_tags?: string[];
    document: LessonDocument;
  };
  context: LessonAutoContext;
  related: LessonRelated[];
}

export interface LessonInsight {
  id?: string;
  text: string;
  evidence_level: LessonEvidenceLevel;
  issue_tags: string[];
  lesson_id: string;
  lesson_title: string;
  category: string;
  is_example: boolean;
  updated_at?: number | string;
}

export interface LessonInsightsResponse {
  insights: LessonInsight[];
  total: number;
  evidence_counts: Record<LessonEvidenceLevel, number>;
  note: string;
}

export interface LessonExportResult {
  filename: string;
  content: string;
}



// -------------------- Training Playbook: deterministic analysis --------------------

export type PlaybookSeverity = "critical" | "warning" | "suggestion" | "info";
export type PlaybookConfidence = "low" | "medium" | "high";
export type PlaybookConfirmation = "confirmed" | "potential";
export type PlaybookCheckStatus = "pass" | "attention" | "unknown";

export interface PlaybookEvidence {
  label: string;
  value: string | number;
  source?: string;
}

export interface PlaybookApply {
  label: string;
  patch: Record<string, number | string | boolean | null>;
  rationale?: string;
}

export interface PlaybookRecommendation {
  id: string;
  rule_id: string;
  title: string;
  severity: PlaybookSeverity;
  confidence: PlaybookConfidence;
  confirmation: PlaybookConfirmation;
  category: string;
  summary: string;
  evidence: PlaybookEvidence[];
  why: string;
  actions: string[];
  expected_effect: string;
  references: string[];
  scope: "preflight" | "live";
  issue_tags: string[];
  apply: PlaybookApply | null;
}

export interface PlaybookChecklistItem {
  id: string;
  label: string;
  category: string;
  question: string;
  why: string;
  beginner: string;
  advanced: string;
  kb_refs: string[];
  status: PlaybookCheckStatus;
  value: string;
  detail: string;
}

export interface PlaybookMetricsSummary {
  points: number;
  first_step: number;
  last_step: number;
  first_train_loss: number | null;
  last_train_loss: number | null;
  best_train_loss: number | null;
  best_val_loss: number | null;
  best_val_step: number | null;
  last_val_loss: number | null;
  last_val_step: number | null;
  train_accuracy: number | null;
  val_accuracy: number | null;
  grad_norm: number | null;
  max_grad_norm: number | null;
  median_grad_norm: number | null;
  vram_used_gb: number | null;
  peak_vram_gb: number | null;
  tok_per_sec: number | null;
  steps_per_second: number | null;
  last_timestamp: number | null;
  learning_rate: number | null;
  sched_phase: string | null;
  sched_factor: number | null;
  total_steps: number | null;
  progress_pct: number | null;
  current_epoch: number | null;
  target_epochs: number | null;
  epoch_pct: number | null;
  train_series: Array<[number, number]>;
  val_series: Array<[number, number]>;
  grad_series: number[];
  tok_series: number[];
}

export interface PlaybookSeriesPoint {
  step: number;
  train_loss?: number;
  val_loss?: number;
  grad_norm?: number;
  vram_used_gb?: number;
  tok_per_sec?: number;
  learning_rate?: number;
}

export interface PlaybookAnalysisContext {
  task: string;
  run_id: string | null;
  run_name: string | null;
  run_status: string | null;
  dataset_name: string | null;
  network_name: string | null;
  parameters: number | null;
  train_tokens: number | null;
  val_tokens: number | null;
  tokens_per_step: number | null;
  updates_per_epoch: number | null;
  total_steps: number | null;
  steps_source: string;
  workspace_id?: string;
}

export interface PlaybookAnalysis {
  schema_version: number;
  generated_at: number;
  scope: "preflight" | "live";
  counts: Record<PlaybookSeverity | "confirmed" | "potential", number>;
  checklist_counts: Record<PlaybookCheckStatus, number>;
  headline: string;
  checklist: PlaybookChecklistItem[];
  recommendations: PlaybookRecommendation[];
  confirmed: string[];
  potential: string[];
  metrics: PlaybookMetricsSummary | null;
  series: PlaybookSeriesPoint[];
  limitations: string[];
  context: PlaybookAnalysisContext;
  generated_by: string;
}

export interface PlaybookKnowledgeArticle {
  id: string;
  title: string;
  category: string;
  summary: string;
  symptoms: string[];
  likely_causes: string[];
  diagnosis: string[];
  fixes: string[];
  prevention: string;
  beginner: string;
  advanced: string;
  metrics: string[];
  references: string[];
  tags: string[];
  evidence: string;
}

export interface PlaybookCatalog {
  schema_version: number;
  categories: string[];
  checklist: Array<{
    id: string;
    label: string;
    category: string;
    question: string;
    why: string;
    beginner: string;
    advanced: string;
    kb_refs: string[];
  }>;
  knowledge: PlaybookKnowledgeArticle[];
  severity_guide: Array<{ id: string; label: string; description: string }>;
  evidence_guide: Array<{ id: string; label: string; description: string }>;
}

export interface PlaybookAnalysisRequest {
  config?: Record<string, unknown>;
  dataset_id?: string | null;
  network_id?: string | null;
  run_id?: string | null;
  include_live?: boolean;
  hardware?: Record<string, unknown> | null;
  live?: Record<string, unknown> | null;
  dataset?: Record<string, unknown> | null;
  network?: Record<string, unknown> | null;
  metrics?: Array<Record<string, unknown>>;
}

export interface WebSocketEvent {
  event_type:
    | "STEP_METRICS"
    | "STATE_CHANGED"
    | "VALIDATION_RESULT"
    | "CHECKPOINT_SAVED"
    | "ALERT"
    | "LOG"
    | "TELEMETRY";
  payload: any;
  timestamp?: number;
}
